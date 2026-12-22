"""Check the report model on CPU without observations or trained weights."""
import run_temporal_unet as run


def main():
    torch = run.torch
    torch.set_num_threads(2)
    torch.manual_seed(2025)
    model = run.new_model(torch.device("cpu")).eval()
    count = run.trainable_parameter_count(model)
    with torch.inference_mode():
        x = torch.zeros(1, len(run.CHANNELS), 256, 256)
        y = model(x)
    if (x.shape[1] != 12 or count != 484033 or tuple(y.shape) != (1, 1, 256, 256)
            or not torch.isfinite(y).all()):
        raise RuntimeError("Unexpected Small U-Net architecture or output")
    print("PASS | synthetic input, untrained weights")
    print("Input", tuple(x.shape), "Output", tuple(y.shape), "Parameters", count)


if __name__ == "__main__":
    main()
