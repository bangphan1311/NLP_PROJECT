
import json
import os
import sys
import time
from pathlib import Path
import torch

OUT = Path(os.environ["RNN_HG_OUTPUT"])
OUT.mkdir(parents=True, exist_ok=True)
records = []
started = 0.0

def epoch_start():
    global started
    torch.cuda.synchronize()
    started = time.perf_counter()


best_dev = None

def score_full_dev(g):
    import numpy as np

    model = g["RNNseq_model"]
    was_training = model.training
    cpu_rng = torch.get_rng_state()
    tp = fp = fn = total = 0

    try:
        model.eval()
        with torch.no_grad():
            for _, inputs, lengths, labels in g["val_dataloader_vua"]:
                device = next(model.parameters()).device
                scores = model(inputs.to(device), lengths.to(device))
                pred = scores.argmax(dim=2).cpu().numpy()
                gold = labels.cpu().numpy()

                # Chỉ chấm token thật, bỏ các vị trí padding cuối câu.
                for row, length in enumerate(lengths.tolist()):
                    p = pred[row, :length]
                    y = gold[row, :length]
                    assert np.all((y == 0) | (y == 1))
                    tp += int(np.sum((p == 1) & (y == 1)))
                    fp += int(np.sum((p == 1) & (y == 0)))
                    fn += int(np.sum((p == 0) & (y == 1)))
                    total += length
    finally:
        model.train(was_training)
        torch.set_rng_state(cpu_rng)

    assert (total, tp + fn) == (38628, 4487), (total, tp + fn)
    return 2.0 * tp / (2 * tp + fp + fn), total

def epoch_end(g, phase, epoch):
    global best_dev
    dev_f1, dev_targets = score_full_dev(g)
    overall_epoch = len(records) + 1

    if best_dev is None or dev_f1 > best_dev["dev_f1"]:
        best_dev = {"epoch": overall_epoch, "phase": phase, "dev_f1": dev_f1}
        temp = OUT / "best_weights.tmp"
        torch.save(g["RNNseq_model"].state_dict(), str(temp))
        temp.replace(OUT / "best_weights.pt")
    torch.cuda.synchronize()
    record = {
        "phase": phase,
        "epoch": epoch + 1,
        "num_iter": g["num_iter"],
        "lr": g["rnn_optimizer"].param_groups[0]["lr"],
        "seconds": round(time.perf_counter() - started, 4)
    }
    record.update(overall_epoch=overall_epoch, dev_f1=dev_f1, dev_targets=dev_targets)
    records.append(record)

    with (OUT / "epoch_log.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")

    print("EPOCH_DONE", record, flush=True)

def save_final(g):
    assert len(records) == 37 and best_dev is not None
    model = g["RNNseq_model"]
    model.load_state_dict(torch.load(str(OUT / "best_weights.pt")))
    config = {
        "num_classes": model.output_to_label.out_features,
        "embedding_dim": model.rnn.input_size,
        "hidden_size": model.rnn.hidden_size,
        "num_layers": model.rnn.num_layers,
        "bidir": model.rnn.bidirectional,
        "dropout1": model.dropout_on_input_to_LSTM.p,
        "dropout2": model.rnn.dropout,
        "dropout3": model.dropout_on_input_to_linear_layer.p
    }

    metadata = {
        "seed": g["r"],
        "batch_size": g["batch_size"],
        "num_epochs": g["num_epochs"],
        "additional_epochs": g["additional_epochs"],
        "num_iter": g["num_iter"],
        "train_sentences": len(g["train_dataset_vua"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "training_with_dev_seconds": sum(r["seconds"] for r in records),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_selection": "highest_dev_metaphor_f1",
        "selected_epoch": best_dev["epoch"],
        "selected_dev_f1": best_dev["dev_f1"]
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "glove_state_dict": g["glove_embeddings"].state_dict(),
        "word2idx": g["word2idx"],
        "idx2word": g["idx2word"],
        "pos2idx": g["pos2idx"],
        "idx2pos": g["idx2pos"],
        "model_config": config,
        "metadata": metadata
    }

    torch.save(checkpoint, str(OUT / "rnn_hg_final_seed4.pt"))
    (OUT / "training_summary.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print("FINAL_CHECKPOINT_SAVED", flush=True)
