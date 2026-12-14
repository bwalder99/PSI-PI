import math


def adjust_learning_rate(
    optimizer,
    epoch,
    lr,
    cos,
    epochs,
    val_loss,
    best_val_loss,
    patience_counter,
    exit_counter,
    patience=5,
    min_delta=1e-2,
    factor=0.8,
):

    print(
        f"[Scheduler] epoch={epoch} "
        f"val={val_loss:.8e} "
        f"best={best_val_loss:.8e} "
        f"patience={patience_counter} "
        f"exit={exit_counter}"
    )

    if cos:
        lr = lr * 0.5 * (1. + math.cos(math.pi * epoch / epochs))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print("[Scheduler] NEW BEST")
 
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    else:
        threshold = best_val_loss * (1.0 - min_delta)

        print(
            f"[Scheduler] threshold={threshold:.8e}, "
            f"improvement={val_loss < threshold}"
        )

        if val_loss < threshold:

            best_val_loss = val_loss
            patience_counter = 0
            exit_counter = 0

            print("[Scheduler] NEW BEST")

        else:

            patience_counter += 1
            exit_counter += 1

            print(
                f"[Scheduler] NO IMPROVEMENT -> "
                f"patience={patience_counter}"
            )

            if patience_counter >= patience:

                for param_group in optimizer.param_groups:
                    param_group["lr"] *= factor

                print(
                    "Learning rate set to:",
                    optimizer.param_groups[0]["lr"]
                )

                patience_counter = 0

    return best_val_loss, patience_counter, exit_counter