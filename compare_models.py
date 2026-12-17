#!/usr/bin/env python3

'''
Variant of validate_model.py which overlays several models on the same pads. The inputs are checkpoints (samples are generated and stored
in the plot directory) and/or the validation samples .npz of earlier runs, for example:
    ./compare_models.py --inputs runA/validation_samples.npz runB/checkpoints/best.pt --labels MDN FM --plot-dir models/MDN_vs_FM
The target is the original of the first input, so all of them should use the same test file. The run directories are not modified, the
metrics of every model are stored in metrics.json. Histograms without a fixed range are binned over all the overlaid samples, so their
metrics can differ a bit from the ones of a single run. All the arguments of validate_model.py also work.
'''

from helpers import *
from helpers_unbinned import *
from helpers_plotting import *
from helpers_style import safe_name

if __name__ == "__main__":

    #Load arguments, the ones which are not specific to this script go to the usual parser
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--inputs", nargs="+", required=True, help="Model checkpoints and/or validation samples .npz to overlay")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend label of each input (default: the name of its run directory)")
    inputs, sys.argv[1:] = parser.parse_known_args()
    if inputs.labels and len(inputs.labels)!=len(inputs.inputs): parser.error(f"got {len(inputs.labels)} --labels for {len(inputs.inputs)} --inputs")
    if "--plot-dir" not in sys.argv: sys.argv += ["--plot-dir", "models/compare"]

    runs, labels, training_infos = [], [], []
    for ii, path in enumerate(inputs.inputs):
        args = parse_input()

        #Load the saved samples or the checkpoint, with their run arguments unless given on the command line
        if path.endswith(".npz"):
            samples = load_validation_samples(path)
            load_checkpoint_args(args, sys.argv[1:], {"args": samples.pop("saved_args")})
        else:
            args.model_checkpoint = [path]
            checkpoint_info = load_checkpoint_args(args, sys.argv[1:])

        label = inputs.labels[ii] if inputs.labels else os.path.basename(os.path.normpath(args.log_dir))
        if label in labels: label += f" ({ii+1})"
        labels.append(label)

        #Generate the samples of a checkpoint, same as validate_model.py
        if not path.endswith(".npz"):
            set_seeds(args.seed)
            if args.test_file is None:
                args.test_file = checkpoint_info.get("args", {}).get("val_file")
            print(f"Loading {label} and the validation set {args.test_file}", flush=True)
            test_loader=get_loader(args.test_file, args, train=False)
            model=load_checkpoint_model(args, checkpoint_info)
            samples = dict(zip(["original", "generated", "jet_list", "unavailable_reasons"], generate_validation_samples([model], test_loader, args)))
            save_validation_samples(args, os.path.join(args.plot_dir, f"validation_samples_{safe_name(label)}.npz"), **samples, labels=["original", label])

            training_infos.append({"label": label})
            load_checkpoint_losses_lr(args, checkpoint_info, training_infos[-1])

        runs.append((args, samples))

    #Remake the loss plots of the checkpoints
    if training_infos:
        train_losses, test_losses, lr_histories, loss_labels = [[info[key] for info in training_infos] for key in ["train_losses", "test_losses", "lr_history", "label"]]
        loss_plot(train_losses, test_losses, out_dir=args.plot_dir, labels=loss_labels)
        lr_plot(lr_histories, out_dir=args.plot_dir, labels=loss_labels)

    #Make validation plots
    results = [{} for _ in runs]
    plot_validation_samples(**combine_validation_samples(runs, labels), results=results)
    with open(os.path.join(args.plot_dir, "metrics.json"), "w") as f:
        json.dump(dict(zip(labels, results)), f, indent=2, default=float)

    print("Done")
