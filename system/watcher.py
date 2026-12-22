import queue
import time
from datetime import datetime
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from predict import IMG_EXT, INCOMING_DIR, ROOT, GarbageClassifier, file_hash
from results_store import StoreUnavailableError, get_store

STABLE_SECONDS = 1.0
STABLE_TIMEOUT = 60.0
RETRY_SECONDS = 10.0


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXT and not path.name.startswith(("~", "."))


def wait_until_stable(path: Path) -> bool:
    deadline = time.monotonic() + STABLE_TIMEOUT
    last_size = -1
    while time.monotonic() < deadline:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return False
        if size > 0 and size == last_size:
            return True
        last_size = size
        time.sleep(STABLE_SECONDS)
    return False


class IncomingHandler(FileSystemEventHandler):
    def __init__(self, inbox: "queue.Queue[Path]"):
        self.inbox = inbox

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._enqueue(Path(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._enqueue(Path(event.dest_path))

    def _enqueue(self, path: Path) -> None:
        if is_image(path):
            self.inbox.put(path)


class AutoLabeler:
    def __init__(self):
        log("Memuat model...")
        self.clf = GarbageClassifier()
        self.store = get_store()
        self.known = self.store.known_hashes()
        self.pending: list[dict] = []
        self.last_retry = 0.0
        log(f"Model {self.clf.run_id} siap | threshold {self.clf.threshold} | {len(self.known)} foto sudah tercatat")

    def process(self, path: Path) -> None:
        if not wait_until_stable(path):
            log(f"LEWATI  {path.name}: file hilang / tidak selesai disalin")
            return
        try:
            data = path.read_bytes()
            h = file_hash(data)
            if h in self.known:
                log(f"ADA     {path.name}: sudah pernah dicatat")
                return
            pred = self.clf.predict(data)
        except Exception as e:
            reason = "file rusak / bukan gambar valid" if "image file format" in str(e) else str(e)
            log(f"GAGAL   {path.name}: {reason}")
            return

        record = self.clf.to_record(pred, path.name, data, source="local", file_link=str(path.resolve()))
        self.known.add(h)
        self.pending.append(record)
        log(
            f"PREDIKSI {path.name}: {pred.pred_label} {pred.confidence:.1%} -> {pred.status} "
            f"(top2: {pred.top2_label} {pred.top2_conf:.1%})"
        )
        self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        self.last_retry = time.monotonic()
        try:
            self.store.append_predictions(self.pending)
        except StoreUnavailableError as e:
            log(f"TERTUNDA {len(self.pending)} hasil: {e} Dicoba lagi tiap {RETRY_SECONDS:.0f} detik.")
            return
        log(f"TERCATAT {len(self.pending)} baris -> {self.store.name}")
        self.pending.clear()

    def retry_due(self) -> bool:
        return bool(self.pending) and time.monotonic() - self.last_retry >= RETRY_SECONDS


def main() -> None:
    INCOMING_DIR.mkdir(exist_ok=True)
    labeler = AutoLabeler()

    inbox: "queue.Queue[Path]" = queue.Queue()
    observer = Observer()
    observer.schedule(IncomingHandler(inbox), str(INCOMING_DIR), recursive=False)
    observer.start()

    existing = sorted(p for p in INCOMING_DIR.iterdir() if p.is_file() and is_image(p))
    for p in existing:
        inbox.put(p)
    log(f"Memantau {INCOMING_DIR.relative_to(ROOT)}\\ ({len(existing)} foto sudah ada dicek dulu). Ctrl+C untuk berhenti.")

    seen_in_queue: set[Path] = set()
    try:
        while True:
            try:
                path = inbox.get(timeout=1.0)
            except queue.Empty:
                seen_in_queue.clear()
                if labeler.retry_due():
                    labeler.flush()
                continue
            if path in seen_in_queue:
                continue
            seen_in_queue.add(path)
            labeler.process(path)
    except KeyboardInterrupt:
        log("Berhenti...")
    finally:
        observer.stop()
        observer.join()
        if labeler.pending:
            labeler.flush()
            if labeler.pending:
                log(f"PERINGATAN: {len(labeler.pending)} hasil belum tercatat karena Excel masih terkunci.")


if __name__ == "__main__":
    main()
