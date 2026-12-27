from pathlib import Path

from transformers import TrainerCallback

PAUSE = Path(__file__).resolve().parent.parent / "runs" / "PAUSE"
PAUSED_EXIT = 3


class PauseCallback(TrainerCallback):
    def __init__(self):
        self.paused = False

    def on_step_end(self, args, state, control, **kwargs):
        if PAUSE.exists():
            self.paused = True
            control.should_save = True
            control.should_training_stop = True


# trainer_state.json is written last, so a checkpoint without it was cut off mid-save
def last_checkpoint(out):
    done = [p for p in Path(out).glob("checkpoint-*") if (p / "trainer_state.json").exists()]
    return str(max(done, key=lambda p: int(p.name.split("-")[1]))) if done else None
