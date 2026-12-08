"""Best-effort reporting for the active conversion, independent of PDF output."""
import json
from time import monotonic, time

from .export import write_json


PHASES = {
    "prepare": "准备录像",
    "probe": "检查录像内容",
    "scan": "扫描画面",
    "motion": "复核画面变化",
    "review": "审核候选页",
    "export": "导出课件",
}


class ConversionProgress:
    def __init__(self, directory, enabled):
        self.path = directory / "processing-progress.json"
        self.enabled = enabled

    def report(self, phase, **fields):
        if not self.enabled:
            return
        try:
            write_json(self.path, {"phase": phase, **fields, "updated_at": time()})
        except OSError:
            # A progress observer or filesystem error must not stop extraction.
            pass

    def track(self, samples, phase, total):
        if not self.enabled:
            yield from samples
            return
        last_update = monotonic()
        self.report(phase, completed=0, total=total)
        completed = 0
        for completed, sample in enumerate(samples, 1):
            now = monotonic()
            if now - last_update >= 2:
                self.report(phase, completed=completed, total=total)
                last_update = now
            yield sample
        self.report(phase, completed=completed, total=total)


def describe_running(entry, directory):
    elapsed = max(0, int(time() - entry["started"]))
    details = f"{entry['title']}（已用 {elapsed} 秒"
    try:
        state = json.loads((directory / "processing-progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    phase = state.get("phase")
    if phase in PHASES and state.get("updated_at", 0) >= entry["started"]:
        details += f"，{PHASES[phase]}"
        if state.get("total"):
            completed, total = state["completed"], state["total"]
            details += f" {completed}/{total} 帧（{completed / total:.0%}）"
        if "pages" in state:
            details += f" {state['pages']} 页"
    else:
        details += "，等待转换器报告"
    return details + "）"
