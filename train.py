"""Trains AudioCNN on ESC-50 with honest splits.

Folds 1-3 train, fold 4 picks the best epoch, fold 5 is touched once at the
end for the reported test accuracy.

    modal run train.py              # full run
    modal run train.py --epochs 3   # smoke test
"""

import modal

app = modal.App(name="WhatsThisSound")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["wget", "unzip", "libsndfile1"])
    .uv_pip_install(requirements=["requirements.txt"])
    .run_commands(
        [
            "cd /tmp && wget -q https://github.com/karolpiczak/ESC-50/archive/master.zip -O esc50.zip",
            "cd /tmp && unzip -q esc50.zip",
            "mkdir -p /opt/esc50-data",
            "cp -r /tmp/ESC-50-master/* /opt/esc50-data/",
            "rm -rf /tmp/ESC-50-master /tmp/esc50.zip",
        ]
    )
    .add_local_python_source("model", "audio", "training")
)

model_volume = modal.Volume.from_name("esc-model", create_if_missing=True)


@app.function(image=image, volumes={"/models": model_volume}, gpu="A10G", timeout=3 * 3600)
def train(epochs: int = 100, run_name: str = "", final: bool = False):
    from training import run

    return run(epochs, run_name, model_volume.commit, final=final)


@app.function(image=image, volumes={"/models": model_volume})
def promote(run_name: str):
    """Makes a finished run the model the endpoint serves."""
    import shutil

    shutil.copy(f"/models/candidate_{run_name}.pth", "/models/best_model.pth")
    model_volume.commit()
    return f"promoted {run_name}"


@app.local_entrypoint()
def main(epochs: int = 100, run_name: str = "", promote_run: str = "", final: bool = False):
    if promote_run:
        print(promote.remote(promote_run))
        return
    print(train.remote(epochs=epochs, run_name=run_name, final=final))
