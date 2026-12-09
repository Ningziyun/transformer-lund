#!/usr/bin/env python3

import os,sys,time
import contextlib

import helpers
import helpers_unbinned
import helpers_plotting

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from torchinfo import summary

class NonFiniteLossError(RuntimeError):
  pass

# ---------------------------------------------------------------------
# Functions for train and test loop
# ---------------------------------------------------------------------
def evaluate_loss(model,args,X,mask=None,c=None):

  w=torch.ones(X.shape[0:-1],device=device) #dim=[Nbatch,Nconst]

  #For all flow-based models
  if args.architecture=="NF" or args.architecture=="Diffusion" or args.architecture=="SDE" or args.architecture=="CNF":
    w2= w.repeat_interleave(X.shape[-1], dim=-1)

  #All the specifics of the loss function for each model
  #Every loss is summed over the features of a constituent and normalised per constituent: per constituent slot
  #without a pad mask (padding is learned as values), per real constituent with one (multi-loss, lundtree)
  if args.architecture=="NF":
    loss=(model.nll_loss(X)).sum() #can't weight sum, the nll is of the whole jet
    return loss,torch.tensor(float(X.shape[0]*X.shape[1]), device=device)
  elif args.architecture=="Diffusion":
    loss=(model.mse_loss(X)*w2).sum()
    return loss,w.sum()
  elif args.architecture=="SDE":
    loss=(model.mse_loss(X)*w2).sum()
    return loss,w.sum()
  elif args.architecture=="CNF":
    loss = (model.nll_loss(X)*w2).sum()
    return loss,w.sum()
  elif args.architecture=="FM":
    loss=model.mse_loss(X, c, mask)
    n_const = X.shape[0]*X.shape[1] if mask is None else (~mask).sum()
    return loss,torch.as_tensor(n_const, dtype=X.dtype, device=device)

  #Auto-regressive models
  if args.architecture=="Transformer" or args.architecture=="MDN" or args.architecture=="MDN-tree":
    inputs = F.pad(input=X[:, :-1, :], pad=(0,0,1,0), mode='constant', value=0) #X[:, :-1, :]   # all but last, with a 0 start token at front #pad=pad(left, right, top, bottom))
    targets = X # the whole f-vector
    pred = model(inputs,c)       # (batch, seq_len-1, feature_dim)

    if args.architecture=="MDN-tree" and mask is None:
        mask = X[..., -1]==model.pad_value #split flag is -1 only for padding
    if args.architecture=="Transformer":
        loss = (model.mse_loss(pred, targets, mask)*w).sum()
    else:
        loss = (model.nll_loss(pred, targets, mask)*w).sum()

    #With a pad mask the per-slot losses are already zero on padding (apart from the stop BCE on the first padded slot),
    #so normalise by the real constituents/nodes only, not all the padded slots
    if mask is not None:
        w = w*(~mask).float()
    return loss, w.sum()

def train(model,train_loader,args,training_info):
  model.train() #Set to training mode to caluclate gradients

  #Store some values
  best_loss=1e6
  epoch_loss=0.0
  n_samples=0
  flops=0
  n_total=0

  #Loop batches
  for batch, X in enumerate(train_loader):

      #input data
      X, mask, jet=helpers.format_input(X, **helpers.format_input_args(args))

      #Count the FLOPs of one real training step (forward+backward), then extrapolate per jet
      counting = training_info["flop_per_jet"] is None
      with (FlopCounterMode(display=False) if counting else contextlib.nullcontext()) as counter:

          #calculate loss across the batch (summed and also seperate averaged value)
          optimizer.zero_grad()
          loss,sum_w =evaluate_loss(model,args, X, mask, jet)
          loss_per_sample = loss / sum_w #average the loss across batch

          #safety check
          if not torch.isfinite(loss_per_sample):
            raise NonFiniteLossError( f"Non-finite training loss at batch {batch}: {loss_per_sample.item()}")

          #backprob
          loss_per_sample.backward()
      if counting: training_info["flop_per_jet"] = counter.get_total_flops() / X.shape[0]

      # Safety to skip places with exploding gradient
      grad_clip = args.grad_clip if (args.grad_clip and args.grad_clip > 0) else float("inf")
      grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
      if not torch.isfinite(grad_norm):
        consecutive_skips += 1
        optimizer.zero_grad(set_to_none=True)   # Adam state untouched
        print(f"WARNING: non-finite grad norm at batch {batch}, skipping batch, {consecutive_skips} in a row)", flush=True)
        if consecutive_skips >= 10:
          raise NonFiniteLossError(f"{consecutive_skips} consecutive non-finite gradients")
        continue
      consecutive_skips = 0

      #backprob
      optimizer.step()

      #safety check
      for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
          raise NonFiniteLossError( f"Non-finite parameter after optimizer step at batch {batch}: {name}")

      #Print loss and save some for later
      if batch % 100 == 0:
        print(f"batch: {batch} loss:{loss_per_sample.item()}", flush=True)
      if loss_per_sample.item()<best_loss: best_loss=loss_per_sample.item()
      epoch_loss += loss.item() #Sum across epoch
      n_samples += sum_w.item()
      flops += training_info["flop_per_jet"] * X.shape[0]
      n_total += X.shape[0]

      if args.test and batch>1000: break

  #Save some epoch metrics
  training_info["flop_history"].append(training_info["flop_history"][-1]+flops) if len(training_info["flop_history"])>0 else training_info["flop_history"].append(flops)
  training_info["N_history"].append(training_info["N_history"][-1]+n_total)     if len(training_info["N_history"])>0    else training_info["N_history"].append(n_total)
  epoch_loss /= n_samples
  print(f"train loss={epoch_loss} best_batch_loss={best_loss}", flush=True)
  return epoch_loss

def test(model, test_loader, args):
  model.eval()  # disable dropout for evaluation

  #Store some values
  n_samples=0
  epoch_loss = 0.0

  # CNF needs gradients; others don't.
  with torch.set_grad_enabled(args.architecture=="CNF"): # CNF needs autograd w.r.t. x to estimate divergence; do NOT use torch.no_grad() here.

    #Loop batches
    for batch, X in enumerate(test_loader):

      #input data
      X, mask, jet=helpers.format_input(X, **helpers.format_input_args(args))

      #calculate loss across the batch (summed, not averaged)
      loss,sum_w = evaluate_loss(model, args, X, mask, jet)

      #safety check
      if not torch.isfinite(loss):
        raise NonFiniteLossError( f"Non-finite test loss at batch {batch}: {loss.item()}")

      #Print loss and save some for later
      if batch % 100 == 0:
        loss_per_sample = loss / sum_w
        print(f"test batch: {batch} loss:{loss_per_sample}", flush=True)
      epoch_loss += loss.item() #sum the loss across the batch, rolling sum across all batches
      n_samples+=sum_w.item()

    #Get the average loss across whole batch
    epoch_loss /= n_samples #Divide total numper of events
    print(f"test loss={epoch_loss}", flush=True)
    return epoch_loss

# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # ---------------------------------------------------------------------
    # Preamble 
    # ---------------------------------------------------------------------
    #Load arguments
    args = helpers_unbinned.parse_input()
    helpers.set_seeds(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device is None else args.device
    print(f"Running on device: {device}", flush=True)

    #If continuing
    if args.model_checkpoint:
        checkpoint_info = helpers.load_checkpoint_args(args, sys.argv[1:])

    # load and preprocess data
    print(f"Loading training set", flush=True)
    train_loader,test_loader=helpers.get_loaders(args)
    X_example, mask_example, jet_example=helpers.format_input(helpers.first_batch(train_loader), **helpers.format_input_args(args)) #without starting a buffer read

    #Shape for later
    input_example={"x":X_example}
    X_shape=X_example.shape
    cond_shape=[0]
    if args.conditional:
        cond_shape=jet_example.shape
        input_example["c"]=jet_example
    autoregressive = args.architecture in ("Transformer", "MDN", "MDN-tree")
    if args.multi_loss and not autoregressive:
        input_example["pad_mask"]=mask_example
    if args.multi_loss:
        mask_shape=mask_example.shape

    # construct model
    if args.model_checkpoint:
        model = helpers.load_checkpoint_model(args, checkpoint_info)
    else:
        model = helpers_unbinned.build_unbinned_model(args, X_shape, cond_shape)
    model.to(device)

    #Make output directory and make metadata file to save arguments
    helpers.save_argument_metadata(args)
    print(f"Logging to {args.log_dir}", flush=True)

    #Plot the model summary
    print("Input shape,",X_shape, flush=True)
    if args.conditional: 
        print("Conditioning shape,", cond_shape, flush=True)
    if args.multi_loss and not autoregressive:
        print("Mask shape,",mask_shape, flush=True)
    if args.architecture=="NF" or args.architecture=="Diffusion" or args.architecture=="SDE" or args.architecture=="CNF" or args.architecture=="FM":
      modelstats=summary(model, input_data=input_example, col_names=["input_size","output_size","num_params","params_percent","mult_adds","trainable"], mode="train")
      print("Output shape,", model(**input_example).shape,flush=True)
    elif autoregressive:
      modelstats=summary(model, input_data=input_example, col_names=["input_size","output_size","num_params","params_percent","mult_adds","trainable"])
      if args.conditional:
          output_example=model(**input_example)
          if isinstance(output_example, tuple): #multi-loss and lund-tree models also return the stop/split logits
            print("Output shape,", output_example[0].shape,output_example[-1].shape, flush=True)
          else:
            print("Output shape,", output_example.shape, flush=True)

    #Set the scheduler
    optimizer = helpers.make_optimizer(args, model)
    scheduler = helpers.make_scheduler(args, optimizer)
    start_epoch = 0
    if args.model_checkpoint:
        start_epoch=helpers.load_checkpoint_scheduler_optimizer(args, checkpoint_info, optimizer, scheduler)

    #Store loss and etc for per-epoch loop
    training_info={
        "best_loss":float("inf"),
        "best_epoch":-1,
        "patience_counter":0,
        "test_losses":[],
        "train_losses":[],
        "lr_history":[],
        "flop_history":[],
        "N_history":[],
        "flop_per_jet":None,
        "stopped_nonfinite":False,
    }
    if args.model_checkpoint:
        helpers.load_checkpoint_losses_lr(args, checkpoint_info, training_info)

    # ---------------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------------
    #Loop over epochs
    train_time = test_time = None
    for epoch in range(start_epoch, args.epochs):
      print(f"\nEpoch {epoch+1}\n-------------------------------", flush=True)
      starttime=time.time()

      current_lr = optimizer.param_groups[0]["lr"]
      training_info["lr_history"].append(current_lr)

      #Run the training loop and check for errors
      try:
        starttime=time.time()
        train_loss = train(model,train_loader,args,training_info)
        training_info["train_losses"].append(train_loss)
        train_time=(time.time()-starttime)/60

        starttime=time.time()
        test_loss = test(model,test_loader,args)
        training_info["test_losses"].append(test_loss)
        test_time=(time.time()-starttime)/60

      except (NonFiniteLossError, AssertionError) as err: #the MDN forward asserts its outputs are finite
        print(f"Stopping due to non-finite value: {err}", flush=True)
        training_info["stopped_nonfinite"] = True
        break
      print("Took %.2f(%.2f) minutes to run training(testing)"%(train_time,test_time), flush=True)

      #Save some best values
      best_metric = test_loss if test_loss is not None else train_loss
      improved = best_metric<training_info["best_loss"]
      if improved:
        training_info["best_loss"]=best_metric
        training_info["best_epoch"]=epoch
        training_info["patience_counter"]=0
      else:
        training_info["patience_counter"]+=1
      

      #Step the scheduler
      helpers.step_scheduler(scheduler, args, metric=best_metric)

      #Checkpoint info
      helpers.save_checkpoint(args, model, epoch, improved, optimizer=optimizer, scheduler=scheduler, training_info=training_info)

      #early stopping
      if training_info["patience_counter"]>=args.patience:
        print("Early stopping", flush=True)
        break

    # ---------------------------------------------------------------------
    # Save info
    # ---------------------------------------------------------------------
    #Make loss plots and scheduler plots
    helpers_plotting.loss_plot(training_info["train_losses"],training_info["test_losses"],out_dir=args.log_dir)
    helpers_plotting.lr_plot(training_info["lr_history"], out_dir=args.log_dir)

    #Store some results in a dictionary
    results={}
    results["model_paramaters"]=modelstats.total_params
    results["mult_adds"]=modelstats.total_mult_adds
    results["best_epoch"]=training_info["best_epoch"]
    results["best_loss"]=training_info["best_loss"]
    results["checkpoint"]="checkpoints/best.pt"
    results["train_time"]=train_time
    results["test_time"]=test_time
    results["train_N"]=train_loader.dataset.n_jets
    results["test_N"]=test_loader.dataset.n_jets
    results["train_losses"]=training_info["train_losses"]
    results["test_losses"]=training_info["test_losses"]
    results["lr_history"]=training_info["lr_history"]
    results["flop_history"]=training_info["flop_history"]
    results["N_history"]=training_info["N_history"]
    results["flop_per_jet"]=training_info["flop_per_jet"]
    results["early_stopped"]=training_info["patience_counter"]>=args.patience

    #Make validation plots, may need to load-in more validation samples if requested
    if args.max_jets is not None and args.max_jets<args.validation_size:
        val_args=dict(max_jets=args.validation_size,**args)
        val_loader=helpers.get_loader(args.test_file, val_args, False)
    else:
        val_loader=test_loader
    if training_info["stopped_nonfinite"]:
      print("Training stopped on a non-finite value; final generated validation plots will be marked unavailable.", flush=True)
      helpers_plotting.validate_unbinned_models([model], val_loader, args, results=results, labels=["target", "generated"], unavailable_model_reasons=["training stopped on nan/inf loss or parameters"],)
    else:
      helpers_plotting.validate_unbinned_models([model], val_loader, args, results=results, labels=["target", "generated"])

    #update metadata with some result ddinfo
    helpers.append_result_metadata(args,results)

    print("Done")
