
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import sleep

import numpy as np
import requests
from tqdm.auto import tqdm
import wfdb
from scipy.io import loadmat
import mat73

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bidmc"

URL_BIDMC = (
    "https://archive.physionet.org/physiobank/database/bidmc"
)

CAPNOBASE_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "capnobase"
)

URL_CAPNOBASE = "https://borealisdata.ca"

DOI_CAPNOBASE = "doi:10.5683/SP2/NLB8IT"

def get_bidmc_records(path=DATA_DIR):
    """Получение списка записей датасета BIDMC."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    records_file = path / "RECORDS"

    if not records_file.exists():
        response = requests.get(
            f"{URL_BIDMC}/RECORDS",
            timeout=30
        )
        response.raise_for_status()

        records_file.write_text(
            response.text,
            encoding="utf-8"
        )

    return records_file.read_text(
        encoding="utf-8"
    ).split()


def _download_file(filename, path, retries=3):
    """Скачивание отдельного файла."""

    destination = path / filename
    temporary = path / f"{filename}.part"

    if destination.exists() and destination.stat().st_size > 0:
        return "skipped"

    for attempt in range(retries):
        try:
            with requests.get(
                f"{URL_BIDMC}/{filename}",
                stream=True,
                timeout=(10, 60)
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as file:
                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):
                        if chunk:
                            file.write(chunk)

            temporary.replace(destination)

            return "downloaded"

        except (requests.RequestException, OSError):
            temporary.unlink(missing_ok=True)

            if attempt == retries - 1:
                raise

            sleep(2 ** attempt)


def download_bidmc(path=DATA_DIR, workers=8, retries=3):
    """Параллельное скачивание датасета BIDMC."""

    path = Path(path)
    records = get_bidmc_records(path)

    if workers < 1 or retries < 1:
        raise ValueError("workers и retries должны быть >= 1")

    files = []

    for record in records:
        files.extend([
            f"{record}.hea",
            f"{record}.dat",
            f"{record}.breath",
            f"{record}n.hea",
            f"{record}n.dat",
        ])

    downloaded = 0
    skipped = 0
    errors = []

    with ThreadPoolExecutor(max_workers=workers) as executor:

        futures = {
            executor.submit(
                _download_file,
                filename,
                path,
                retries
            ): filename
            for filename in files
        }

        with tqdm(
            total=len(files),
            desc="BIDMC",
            unit="file",
            colour="green",
            dynamic_ncols=True,
            smoothing=0.1
        ) as progress:

            for future in as_completed(futures):

                filename = futures[future]

                try:
                    result = future.result()

                    if result == "downloaded":
                        downloaded += 1
                    else:
                        skipped += 1

                except Exception as error:
                    errors.append((filename, str(error)))

                progress.set_postfix(
                    downloaded=downloaded,
                    skipped=skipped,
                    errors=len(errors),
                    refresh=False
                )

                progress.update(1)

    print("\nРезультаты загрузки BIDMC")
    print(f"Записей:    {len(records)}")
    print(f"Файлов:     {len(files)}")
    print(f"Скачано:    {downloaded}")
    print(f"Пропущено:  {skipped}")
    print(f"Ошибок:     {len(errors)}")
    print(f"Каталог:    {path.resolve()}")

    if errors:
        print("\nНе удалось скачать:")

        for filename, error in errors:
            print(f"  {filename}: {error}")

        raise RuntimeError(
            f"Не удалось скачать {len(errors)} файлов"
        )

    return path

def load_bidmc(record_name, path=DATA_DIR):
    path = Path(path)

    record = wfdb.rdrecord(str(path / record_name))
    numerics = wfdb.rdrecord(str(path / f"{record_name}n"))
    annotation = wfdb.rdann(str(path / record_name), "breath")

    signals = {
        name.strip().rstrip(","): record.p_signal[:, i]
        for i, name in enumerate(record.sig_name)
    }

    return {
        "name": record_name,
        "fs": record.fs,
        "time": np.arange(record.sig_len) / record.fs,

        "ecg": signals.get("II"),
        "ppg": signals.get("PLETH"),
        "resp": signals.get("RESP"),

        "signals": signals,

        "breath_samples": annotation.sample,
        "breath_times": annotation.sample / record.fs,
        "breath_channels": annotation.chan,

        "numerics": {
            name.strip().rstrip(","): numerics.p_signal[:, i]
            for i, name in enumerate(numerics.sig_name)
        },

        "numerics_fs": numerics.fs,
        "metadata": record.comments,
    }

def load_all_bidmc(path=DATA_DIR):
    records = get_bidmc_records(path)

    return [
        load_bidmc(record, path)
        for record in tqdm(
            records,
            desc="Reading BIDMC",
            unit="record",
            colour="blue"
        )
    ]


def get_capnobase_records():
    """Получение списка файлов CapnoBase."""

    with requests.get(
        f"{URL_CAPNOBASE}/api/datasets/:persistentId/",
        params={"persistentId": DOI_CAPNOBASE},
        timeout=30
    ) as response:
        response.raise_for_status()
        metadata = response.json()

    files = metadata["data"]["latestVersion"]["files"]

    records = [
        {
            "id": item["dataFile"]["id"],
            "name": item["dataFile"]["filename"],
            "size": item["dataFile"].get("filesize")
        }
        for item in files
        if item["dataFile"]["filename"].endswith("_8min.mat")
    ]

    if not records:
        raise RuntimeError("Файлы CapnoBase не найдены")

    return sorted(records, key=lambda x: x["name"])


def _download_capnobase_file(record, path, retries):
    """Скачивание отдельного файла."""

    destination = path / record["name"]
    temporary = path / f'{record["name"]}.part'
    size = record["size"]

    if destination.exists():
        if size is not None and destination.stat().st_size == size:
            return "skipped"

    url = f'{URL_CAPNOBASE}/api/access/datafile/{record["id"]}'

    for attempt in range(retries):
        try:
            with requests.get(
                url,
                stream=True,
                timeout=(10, 120)
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as file:
                    for chunk in response.iter_content(65536):
                        if chunk:
                            file.write(chunk)

            if size is not None and temporary.stat().st_size != size:
                raise IOError("Размер файла не совпадает")

            temporary.replace(destination)

            return "downloaded"

        except (requests.RequestException, OSError):
            temporary.unlink(missing_ok=True)

            if attempt == retries - 1:
                raise

            sleep(2 ** attempt)


def download_capnobase(
    path=CAPNOBASE_DIR,
    workers=8,
    retries=3
):
    """Параллельное скачивание CapnoBase."""

    if workers < 1 or retries < 1:
        raise ValueError("workers и retries должны быть >= 1")

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    records = get_capnobase_records()

    downloaded = 0
    skipped = 0
    errors = []

    with ThreadPoolExecutor(max_workers=workers) as executor:

        futures = {
            executor.submit(
                _download_capnobase_file,
                record,
                path,
                retries
            ): record["name"]
            for record in records
        }

        with tqdm(
            total=len(records),
            desc="CapnoBase",
            unit="file",
            colour="green",
            dynamic_ncols=True
        ) as progress:

            for future in as_completed(futures):
                try:
                    result = future.result()

                    if result == "downloaded":
                        downloaded += 1
                    else:
                        skipped += 1

                except Exception as error:
                    errors.append(
                        (futures[future], str(error))
                    )

                progress.set_postfix(
                    downloaded=downloaded,
                    skipped=skipped,
                    errors=len(errors),
                    refresh=False
                )

                progress.update(1)

    print("\nРезультаты загрузки BIDMC")
    print(f"Записей:    {len(records)}")
    print(f"Скачано:    {downloaded}")
    print(f"Пропущено:  {skipped}")
    print(f"Ошибок:     {len(errors)}")
    print(f"Каталог:    {path.resolve()}")

    for filename, error in errors:
        print("\nНе удалось скачать:")

        print(f"{filename}: {error}")

    if errors:
        raise RuntimeError(
            f"Не удалось скачать {len(errors)} файлов"
        )

    return path


def load_capnobase(record_name, path=CAPNOBASE_DIR):
    """Считывание физиологических сигналов CapnoBase."""

    path = Path(path)

    filename = Path(record_name).with_suffix(".mat").name

    try:
        raw = loadmat(
            path / filename,
            simplify_cells=True
        )
    except NotImplementedError:
        raw = mat73.loadmat(str(path / filename))

    signal = raw["signal"]
    labels = raw["labels"]
    samplingrate = raw["param"]["samplingrate"]
    reference = raw["reference"]

    ecg = np.asarray(
        signal["ecg"]["y"], dtype=float
    ).reshape(-1)

    ppg = np.asarray(
        signal["pleth"]["y"], dtype=float
    ).reshape(-1)

    resp = np.asarray(
        signal["co2"]["y"], dtype=float
    ).reshape(-1)

    fs_ecg = float(samplingrate["ecg"])
    fs_ppg = float(samplingrate["pleth"])
    fs_resp = float(samplingrate["co2"])

    if not fs_ecg == fs_ppg == fs_resp:
        raise ValueError(
            "Частоты дискретизации сигналов различаются"
        )

    if not len(ecg) == len(ppg) == len(resp):
        raise ValueError(
            "Длины сигналов различаются"
        )

    fs = fs_ecg

    time = np.arange(len(ecg)) / fs

    # Разметка начала вдохов
    breath_samples = np.asarray(
        labels["co2"]["startinsp"]["x"],
        dtype=float
    ).reshape(-1)

    breath_samples = breath_samples[
        np.isfinite(breath_samples)
    ].astype(np.int64)

    breath_samples = breath_samples[
        (breath_samples >= 0)
        & (breath_samples < len(resp))
    ]

    breath_samples = np.unique(breath_samples)

    breath_channels = np.zeros(
        len(breath_samples),
        dtype=int
    )

    signals = {
        "II": ecg,
        "PLETH": ppg,
        "RESP": resp
    }

    numerics = {
        "HR": np.asarray(
            reference["hr"]["ecg"]["y"]
        ).reshape(-1),

        "PULSE": np.asarray(
            reference["hr"]["pleth"]["y"]
        ).reshape(-1),

        "RESP": np.asarray(
            reference["rr"]["co2"]["y"]
        ).reshape(-1)
    }

    numerics_time = {
        "HR": np.asarray(
            reference["hr"]["ecg"]["x"]
        ).reshape(-1),

        "PULSE": np.asarray(
            reference["hr"]["pleth"]["x"]
        ).reshape(-1),

        "RESP": np.asarray(
            reference["rr"]["co2"]["x"]
        ).reshape(-1)
    }

    return {
        "name": Path(filename).stem,
        "fs": fs,
        "time": time,

        "ecg": ecg,
        "ppg": ppg,
        "resp": resp,

        "signals": signals,

        "breath_samples": breath_samples,
        "breath_times": breath_samples / fs,
        "breath_channels": breath_channels,

        "numerics": numerics,
        "numerics_fs": None,
        "numerics_time": numerics_time,

        "metadata": raw.get("meta", {})
    }


def load_all_capnobase(path=CAPNOBASE_DIR):
    path = Path(path)

    records = sorted(path.glob("*_8min.mat"))

    if not records:
        raise FileNotFoundError(
            "CapnoBase не скачан"
        )

    return [
        load_capnobase(record.name, path)
        for record in tqdm(
            records,
            desc="Reading CapnoBase",
            unit="record",
            colour="blue"
        )
    ]
