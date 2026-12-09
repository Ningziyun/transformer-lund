import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.optim.lr_scheduler import LambdaLR
torch.multiprocessing.set_sharing_strategy("file_system")
from torchviz import make_dot

import normflows as nf
from torchdiffeq import odeint_adjoint as odeint

import helpers_lundtree
import models_vqvae

# ---------------------------------------------------------------------
# Model configs: every model stores its constructor arguments in model.config, so a checkpoint
# can rebuild it with build_model(architecture, config) without the original run arguments
# ---------------------------------------------------------------------
def _init_config(local_vars):
    """Constructor arguments from locals() at the top of __init__ (shapes stored as plain lists)."""
    config = {}
    for key, value in local_vars.items():
        if key in ("self", "__class__"):
            continue
        config[key] = list(value) if isinstance(value, (torch.Size, tuple)) else value
    return config

# ---------------------------------------------------------------------
# Simple auto-regressive NN
# ---------------------------------------------------------------------
class model_DNN(nn.Module):
  def __init__(self, dim1, dim2):
      super(model_DNN, self).__init__()

      self.dim1=dim1-1
      self.dim2=dim2

      self.fc1 = nn.Linear(self.dim1*self.dim2, 128)
      self.act1=nn.ReLU()
      self.fc2 = nn.Linear(128,128)
      self.act2=nn.ReLU()
      self.fc3 = nn.Linear(128, self.dim1*self.dim2)

  def forward(self, x):
      x=torch.flatten(x,start_dim=1)
      x = self.act1(self.fc1(x))
      x = self.act2(self.fc2(x))
      x = self.fc3(x)
      x = torch.reshape(x,[x.shape[0],self.dim1,self.dim2])
      return x

# ---------------------------------------------------------------------
# Re-used blocks
# ---------------------------------------------------------------------
class N_MLP_Embed(nn.Module):
    """
    As opposted to taking nn.Embedding which sends N=4 and N=5 to distinct vectors, apply a linear transform and an MLP on this
    Either:
    linear: N / n_max puts the input in [0,1]
    log: log(1 + N) compresses the high end tails

    """
    def __init__(self, n_max, embed_dim, transform="linear"):
        super().__init__()
        self.n_max, self.transform = n_max, transform
        self.net = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, N): # N: [B] long
        x = N.float()[:, None]
        if self.transform=="log":
            x = torch.log1p(x) / math.log1p(self.n_max)
        elif self.transform=="linear":
            x /= self.n_max
        return self.net(x) # [B, E]

class Sinusoidal_Time_Embedding(nn.Module):
    """
    Standard sinusoidal timestep embedding. Converts t -> [sin(w_0 t),cos(w_0 t),sin(w_1 t),cos(w_1 t), ...] with w_i = max_period^(−i/half)
    Can also do a normal embedding?
    t: (B,)
    """
    def __init__(self, dim, max_period=100, unit_interval=True):
        super().__init__()
        self.dim = dim
        self.max_period = float(max_period)
        self.unit_interval = unit_interval

    def forward(self, t):
        if self.dim==1:
            if self.unit_interval:
                return t
            else:
                return t / self.max_period
    
        else:
            half = self.dim // 2
            freqs = torch.exp( -math.log(self.max_period) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
            if self.unit_interval: args = 2*math.pi * t * freqs #if in NF/FM, with interval t\in[0,1] add 2pi for angular freq so first freq=1 rotaion
            else: args = t * freqs #for Diffusion t\in[0,timesteps-1], if integer t sin(2pi*t)=0

            emb = torch.cat( [torch.sin(args), torch.cos(args)], dim=-1)
            if self.dim % 2 == 1: emb = F.pad(emb, (0, 1)) #pad an extra zero if odd dimension

            return emb

class VectorFieldTrans(nn.Module):
  """
  Conditional vector field: dz/dt = f(z, t, c, token_context)
  z: [B, C, F]
  c: [B, E] per-jet conditioning, already embedded (e.g. jet kinematics plus multiplicity), also given to the registers
  token_context: [B, C, E] per-token conditioning, already embedded (e.g. the shape of each Lund-tree node)
  """
  def __init__(self, n_feat, n_max, embed_dim=256, num_heads=2, num_layers=2, ff_dim=512, time_dim=64, n_register=4, positional=False):
    super().__init__()

    self.n_feat=n_feat
    self.n_max=n_max
    self.embed_dim=embed_dim
    self.ff_dim=ff_dim
    self.num_heads=num_heads
    self.num_layers=num_layers
    self.time_dim=time_dim
    self.n_register=n_register

    #Add the embedding layer
    self.embed = nn.Sequential(nn.Linear(self.n_feat, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))

    #specify the transformer block and number of layers
    encoder_layer=nn.TransformerEncoderLayer(d_model=self.embed_dim, nhead=self.num_heads, dim_feedforward=self.ff_dim, dropout=0.0, batch_first=True)
    self.encoder = nn.TransformerEncoder(encoder_layer, self.num_layers)

    #Now de-embed back to original output
    self.deembed = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.n_feat))
    nn.init.zeros_(self.deembed[-1].weight)   # start near v = 0, like a fresh flow
    nn.init.zeros_(self.deembed[-1].bias)

    self.time_emb = Sinusoidal_Time_Embedding(time_dim)
    self.time_proj = nn.Linear(time_dim, embed_dim)

    # learned register tokens
    if n_register > 0:
        self.registers = nn.Parameter(0.02 * torch.randn(1, n_register, embed_dim))

    # learned position embedding, for sequences whose order carries information (preorder Lund trees). Without it the
    # encoder is permutation equivariant, which is fine for constituent sets
    self.positional = positional
    if positional:
        self.pos_embed = nn.Parameter(torch.zeros(1, n_max, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

  def forward(self, z, t, c=None, valid=None, token_context=None):
    tt = t.expand(z.shape[0], 1) #should be on device
    if self.time_dim>1:
        tt = self.time_emb(tt)
    conds=self.time_proj(tt)[:, None, :] #put into same embedding/dimension as input

    #Add conditiong via injection
    if c is not None:
        conds = conds + c[:, None, :]
    if valid is None:
        valid = torch.ones(z.shape[0], self.n_max, dtype=torch.bool, device=z.device)
    zctr=self.embed(z) + conds # (batch, seq_len, embed_dim)
    if token_context is not None:
        zctr = zctr + token_context
    if self.positional:
        zctr = zctr + self.pos_embed

    # prepend registers, which also receive g, so they are never masked
    if self.n_register > 0:
        reg = self.registers.expand(z.shape[0], self.n_register, -1) + conds # [B, n_register, E]
        zctr = torch.cat([reg, zctr], dim=1)

    #key_pad mask to avoid looking at padded values. True=padded and has dim=[batch_size, seq_len]
    if self.n_register>0:
        pad = torch.cat([torch.zeros(z.shape[0], self.n_register, dtype=torch.bool, device=z.device), ~valid], dim=1)
    else:
        pad=~valid

    if valid.all(): #FIXME torchsummary causes an error here with all-zero srk_key_padding_mask
        zctr = self.encoder(zctr)
    else:
        zctr = self.encoder(zctr, src_key_padding_mask=pad)
    return self.deembed(zctr[:, self.n_register:])  # drop registers -> [B, n_max, n_feat]

    #Below instead adds conditioning as prefix token, not reccomended for low layers
    '''
    #Add the conditioning and time dimensions
    extras = [self.time_proj(tt)]
    if c is not None:
        c = c[:, None, :]
        extras.append(c)
    if N is not None:
        N = N[:, None, :]
        extras.append(N)
    if valid is None:
        valid = torch.ones(z.shape[0], self.n_max, dtype=torch.bool, device=z.device)
    extras = torch.stack(extras, dim=1) # [B, n_extra, E]
    n_extra = extras.shape[1]
    h = torch.cat([extras, self.embed(z)], dim=1)

    #key_pad mask to avoid looking at padded values. True=padded and has dim=[batch_size, seq_len]
    pad = torch.cat([torch.zeros(z.shape[0], n_extra, dtype=torch.bool, device=z.device), ~valid], dim=1)

    #Go through encoder
    if N is None and c is None: #FIXME not sure why the pad mask is causing a crash for the all ones case #FIXME: should be fixed
        zct = self.encoder(zct)
    else:
        zct = self.encoder(zct, src_key_padding_mask=pad)

    #De-embed, only get dimensions mathcing input
    zct=self.deembed(zct[:,n_extra:,:])
    '''

    return zct

class VectorFieldNN(nn.Module):
  """
  Conditional vector field: dz/dt = f(z, t, c)
  z: [B, D]
  c: [B, C] (context)
  """
  def __init__(self, z_dim, c_dim, hidden_dim, time_dim=1):
    super().__init__()
    self.time_dim=time_dim
    self.c_dim=c_dim

    if self.time_dim==1:
        self.net = nn.Sequential(
          nn.Linear(z_dim + c_dim + 1, hidden_dim),  # +1 for time embedding (t)
          nn.SiLU(),
          nn.Linear(hidden_dim, hidden_dim),
          nn.SiLU(),
          nn.Linear(hidden_dim, z_dim),
        )

    else:
        self.net = nn.Sequential(
          nn.Linear(z_dim + c_dim + time_dim, hidden_dim),
          nn.SiLU(),
          nn.Linear(hidden_dim, hidden_dim),
          nn.SiLU(),
          nn.Linear(hidden_dim, z_dim),
        )
        self.time_emb = Sinusoidal_Time_Embedding(time_dim)

  def forward(self, z, t, c=None):
    tt = t.expand(z.shape[0], 1) #should be on device
    if self.time_dim>1:
        tt = self.time_emb(tt)
    zct = torch.cat([z, tt], dim=-1)

    if self.c_dim>0:
        zct = torch.cat([zct, c], dim=-1)

    return self.net(zct)

# ---------------------------------------------------------------------
# Autoregressive trasnformer model
# ---------------------------------------------------------------------
class model_autoregressive_transformer(nn.Module):
  """
  Auto-regressive trasnformer, learns next element prediction p(x_i|x_{<i}). During training takes x[0:-1] and learns to predict x[1:] via a transformer. For generation always needs a seed x[0], then can recursively generate the rest of the elements
  """
  def __init__(self, input_dim, cond_dim=0, embed_dim=256, num_heads=2, num_layers=2, ff_dim=512, n_register=4, multi_loss=False, pad_value=-1):
      config = _init_config(locals())  # constructor arguments: rebuild with build_model()
      super(model_autoregressive_transformer, self).__init__()
      self.config = config

      self.input_dim=input_dim
      self.cond_dim = cond_dim
      self.embed_dim=embed_dim
      self.ff_dim=ff_dim
      self.num_heads=num_heads
      self.num_layers=num_layers
      self.n_register=n_register
      self.multi_loss=multi_loss
      self.pad_value=pad_value

      #Add the embedding layer
      self.embed = nn.Sequential(nn.Linear(self.input_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))

      #specify the transformer block and number of layers
      encoder_layer=nn.TransformerEncoderLayer(d_model=self.embed_dim, nhead=self.num_heads, dim_feedforward=self.ff_dim, dropout=0.1, batch_first=True)
      self.encoder = nn.TransformerEncoder(encoder_layer, self.num_layers)

      #Layer norm:
      self.norm = nn.LayerNorm(embed_dim)

      #Now de-embed back to original output
      self.deembed = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.input_dim))

      #Add a embedding layer for the conditional info as well
      if cond_dim>0:
        self.cond_embed = nn.Sequential(nn.Linear(cond_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

      #Add a network to learn the BCE loss of next token being padded
      if self.multi_loss:
        self.stop_head = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, 1))

      #Add register tokens
      if self.n_register > 0:
        self.registers = nn.Parameter(torch.zeros(1, self.n_register, self.embed_dim))
        nn.init.trunc_normal_(self.registers, std=0.02)

  def forward(self, x, c=None):

      seq_len = x.shape[1] # (batch, seq_len, feature_dim)

      # Embed the N-dim vector into the embedded space
      h = self.embed(x)
      if self.cond_dim>0:
          #Additive injection
          #h = h + self.cond_embed(c).unsqueeze(1) # Add context embedding into const embedding

          #Prefix conditioning, replace zero-start token with the conditioned token
          c = self.cond_embed(c).unsqueeze(1)  # (B, 1, E)
          h = torch.cat([c, h[:, 1:, :]], dim=1)  # replace start-token embedding with cond

      if self.n_register > 0:
        reg = self.registers.expand(x.shape[0], self.n_register, -1)       # (B, R, E)
        h = torch.cat([h[:, :1], reg, h[:, 1:]], dim=1)  #Add register between start token and the rest (B, 1+R+seq_len-1, E)

      # Causal mask prevents looking ahead
      L = seq_len + self.n_register
      causal_mask = torch.triu(torch.ones(L, L), diagonal=1).bool().to(x.device)
      if self.n_register > 0:
        causal_mask[:self.n_register + 1, :self.n_register + 1] = False  #Allows start token and registers to fully attend each other

      # Take the x[0:-1] embedded and learn the embedded x[1:]
      encoded = self.encoder(h, mask=causal_mask)  
      #encoded = self.norm(encoded)

      # Drop the register outputs so shapes match the original model
      if self.n_register > 0:
        encoded = torch.cat([encoded[:, :1], encoded[:, 1 + self.n_register:]], dim=1)  #Remove registers which are between the start-token and the rest (B, seq_len, E)

      if self.multi_loss:
          return self.deembed(encoded), self.stop_head(encoded).squeeze(-1)  # (batch, seq_len, feature_dim), (batch, seq_len)
      else:
          return self.deembed(encoded) # (batch, seq_len, feature_dim)

  def mse_loss(self, pred, targets, pad_mask=None, lambda_bce=1):
      #pad_mask is 1 for padded values

      if self.multi_loss:
          features,exists=pred

          # regression next-step prediction, mask the padded
          loss_fn = nn.MSELoss(reduction='none')
          loss_reg=loss_fn(features,targets)
          loss_reg=loss_reg.masked_fill(pad_mask.unsqueeze(-1), 0.0).sum(dim=-1) #mask to only unpadded values, reduce to [B, C]

          first_pad = pad_mask.int().argmax(dim=1) 
          bce_mask = torch.zeros_like(pad_mask)
          bce_mask[torch.arange(targets.shape[0]), first_pad]=1

          # BCE for stop prediction, mask everything except for last token
          loss_fn2 = nn.BCEWithLogitsLoss(reduction='none') #expects logits
          loss_bce=loss_fn2(exists,(pad_mask).float()) #[B,C]
          first_pad = pad_mask.int().argmax(dim=1) #get index of first padded
          bce_mask = torch.zeros_like(pad_mask)
          bce_mask[torch.arange(targets.shape[0]), first_pad]=1 #is now false everywhere expect for padded point
          bce_mask=pad_mask & ~(bce_mask.bool()) #mask include all real values, plus first padded
          loss_bce = loss_bce.masked_fill(bce_mask, 0.0)

          return loss_reg+lambda_bce*loss_bce
      else:
          loss_fn = nn.MSELoss(reduction='none')   # regression next-step prediction
          return loss_fn(pred,targets).sum(dim=-1) #Sum over all the training sample

  @torch.no_grad()
  def generate(self, out_dimensions, c=None):
      device = next(self.parameters()).device
      if c is not None:
        c = c.to(device)
      seq=torch.zeros(out_dimensions[0],1,out_dimensions[2],device=device) #jet sequence to fill, start with 0-padded start jet, conditional generation will replace this in forward
      active = torch.ones(out_dimensions[0], dtype=torch.bool, device=device) #which elements are active

      steps=out_dimensions[1]
      for _ in range(steps): #loop over length
          pred = self.forward(seq, c) #get next element prediction, gives you N prediction for N inputs

          #if using the stop head
          if self.multi_loss:
            pred,stop = pred
            stop_prob = torch.sigmoid(stop[:, -1])
            finished = stop_prob > torch.rand(out_dimensions[0], device=device) #stop jet if prob > random-uniform
            active = active & ~finished

          next_pred = pred[:, -1:, :] # Just take the last prediction
          next_pred = torch.where(active[:, None, None], next_pred, torch.full_like(next_pred, self.pad_value)) #But first check if active, otherwise pad
          seq = torch.cat([seq, next_pred], dim=1) #append it to the sequence

      return seq[:,1:,:]

class model_autoregressive_transformer_MDN(model_autoregressive_transformer):
  """
  Exactly like the previous auto-regressive model, but models the next prediction as a gaussian mixture model as opposed to exact value. Seems to avoid mode collapse
  """
  def __init__(self, input_dim, cond_dim=0, n_mix=25, embed_dim=256, num_heads=2, num_layers=2, ff_dim=512, n_register=4, multi_loss=False, max_range=None, pad_value=-1, circular_dims=None):
      config = _init_config(locals())  # constructor arguments: rebuild with build_model()
      super(model_autoregressive_transformer_MDN, self).__init__(input_dim, cond_dim, embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, ff_dim=ff_dim, n_register=n_register, multi_loss=multi_loss, pad_value=pad_value)
      self.config = config #the parent constructors overwrite it with their own (reduced) arguments

      self.n_mix=n_mix
      self.max_range=max_range

      #Angles in (-pi,pi] modelled with a von Mises instead of a gaussian, its log_sigma2 slot holds log(1/kappa)
      self.circular_dims=list(circular_dims or [])

      #Final space is now a multi-D Gaussian mixture model: prod \alpha_i Gaus(\arrow\mu_i,\arrow\sigma_i) , where dimension=length of ouput (aka 4 for 4-vec)
      self.deembed = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim,self.n_mix*(1+input_dim+input_dim)))

  def forward(self, x, c=None):
      #Get the usual network result, note we overloaded the original forward to give MDN values and not truly auto-regressive

      if self.multi_loss:
          encoded,stop=super().forward(x, c)
      else:
          encoded=super().forward(x, c) #[Nbatch,Nconst,Nmix*(1+2*Ninput)]

      # split into mixture components: here alpha=norm (logits will softmax later), mu=center, log_sigma2=log(variance)
      encoded=encoded.view(encoded.shape[0],encoded.shape[1],self.n_mix,(1+self.input_dim+self.input_dim)) #[Nbatch,Nconst,Nmix,(1+2*Ninput)]
      alpha=encoded[:,:,:,0] #[batch,Nconst,Nmix]
      mu=encoded[:,:,:,1:self.input_dim+1] #[batch,Nconst,Nmix,Ninput]
      log_sigma2 = encoded[..., self.input_dim+1:] #[batch,Nconst,Nmix,Ninput]

      # constraints, don't do in-line replacements of tensors as can mess with gradients
      #alpha = nn.functional.softmax(alpha, dim=-1) #weights need to be normalized
      if self.max_range: 
          mu=torch.clamp(mu,-1*self.max_range,self.max_range)
          log_sigma2 = torch.clamp(log_sigma2, -7.0, 2*math.log(self.max_range))
      else:
          log_sigma2 = torch.clamp(log_sigma2, -7.0, None)

      assert torch.isfinite(alpha).all()
      assert torch.isfinite(mu).all()
      assert torch.isfinite(log_sigma2).all()

      if self.multi_loss:
          return torch.cat([alpha.unsqueeze(-1),mu,log_sigma2],dim=-1), stop
      else:
          return torch.cat([alpha.unsqueeze(-1),mu,log_sigma2],dim=-1)

  def mixture_log_prob(self, inputs, targets):
    """Log-likelihood of targets [Nbatch,NConst,Ninputs] under the mixture parameters, returns [Nbatch,NConst]"""
    ninputs=targets.shape[-1]

    alpha=inputs[..., 0] #[Nbatch,NConst,Nmix]
    mu=inputs[..., 1:ninputs+1] #target: [Nbatch,NConst,Nmix,Ninputs]
    log_sig2=inputs[..., ninputs+1:] #target: [Nbatch,NConst,Nmix,Ninputs]
    sig2 = torch.exp(log_sig2)

    #target: [Nbatch,NConst,Ninputs]
    targets = targets.unsqueeze(2)  # target: [Nbatch,NConst,1,Ninputs]

    # central term, sum over the input vector dimension: (sum_{j=1}^{N_input} (x-mu_j)^2/2sigma_j^2)
    Z_term = torch.sum(((targets - mu)**2 / (2*sig2)), dim=-1)  #[Nbatch,NConst,Nmix]

    # Norm term: sum_{j=1}^{N_input} 0.5*log(det|covariance|)+N_input/2*log(2pi) #Assume diagonal and no const = 0.5*sum_{j=1}^{Ninput} sigma_j^2
    sig_term = 0.5*torch.sum(log_sig2+math.log(2*math.pi), dim=-1)  #[Nbatch,NConst,Nmix]

    if self.circular_dims:
      #Swap the gaussian terms of the circular dimensions for the von Mises: kappa*cos(x-mu) - log(2pi*I0(kappa))
      circ = self.circular_dims
      kappa = torch.exp(-log_sig2[..., circ])
      Z_term = Z_term - torch.sum(((targets[..., circ] - mu[..., circ])**2 / (2*sig2[..., circ])), dim=-1)
      sig_term = sig_term - 0.5*torch.sum(log_sig2[..., circ]+math.log(2*math.pi), dim=-1)
      log_vm = kappa*torch.cos(targets[..., circ] - mu[..., circ]) - math.log(2*math.pi) - (torch.log(torch.special.i0e(kappa)) + kappa) #I0(k)=i0e(k)*exp(k)
      Z_term = Z_term - torch.sum(log_vm, dim=-1)

    #the mixture term: log(alpha_i), al
    #alpha_term=torch.log(alpha)
    alpha_term=F.log_softmax(alpha, dim=-1) #more stable to log_softmax

    #Total log prob of the datapoint, sum over mixture: log(p_{sample})=log(sum_{i=1}^{N_mix} alpha,i*exp{-sig_term,i}*exp{-Z_term,i})
    #Make simpler and more stabler by doing the log-sum-exp: log(p_sample)=log(sum_{i=1}^{N_mix} exp{alpha_term,i - Z_term,i -exp{sig_term,i})
    return torch.logsumexp(alpha_term - Z_term - sig_term, dim=-1) #[Nbatch,NConst]

  def nll_loss(self, inputs, targets, pad_mask=None, lambda_bce=1.0):
    if self.multi_loss:
         inputs,exists=inputs
    log_prob = self.mixture_log_prob(inputs, targets)

    # -log(p)= -log(prod {p_sample}) = -sum log(p_{sample})
    if self.multi_loss:
      #Regression, mask to only unpadded values
      loss_reg=-log_prob.masked_fill(pad_mask, 0.0) #Regression

      # BCE for stop prediction, mask everything except for last token
      loss_fn2 = nn.BCEWithLogitsLoss(reduction='none') #expects logits
      loss_bce=loss_fn2(exists,(pad_mask).float()) #[B,C]
      first_pad = pad_mask.int().argmax(dim=1) #get index of first padded
      bce_mask = torch.zeros_like(pad_mask)
      bce_mask[torch.arange(targets.shape[0]), first_pad]=1 #is now false everywhere expect for padded point
      bce_mask=pad_mask & ~(bce_mask.bool()) #mask include all real values, plus first padded
      loss_bce = loss_bce.masked_fill(bce_mask, 0.0)

      return loss_reg + lambda_bce*loss_bce
    else:
      return -log_prob.sum() #Sum over all the training sample

  def sample_mixture(self, pred, ninputs):
      """Sample one element per batch entry from mixture parameters [Nbatch,Nmix,1+2*Ninput]"""
      alpha=F.softmax(pred[:,:,0], dim=-1) # [Nbatch, Nmix]
      mu=pred[:,:, 1:ninputs+1] #[Nbatch,Nmix,Ninput]
      log_sig2=pred[:,:, ninputs+1:] #[Nbatch,Nmix,Ninput]
      sig2 = torch.exp(log_sig2)
      batch_idx=torch.arange(pred.shape[0],device=pred.device) #For some smoother slicing later

      # sample component index, grab the multi-nominal result, which returns the selected mix compoenent
      comp = torch.multinomial(alpha, 1).squeeze(-1)  # (B,)

      # Sample the whole MDN distribution by getting the mu and cov-matrix for this component and sample from it
      loc=mu[batch_idx,comp,:] #(Nbatch,Ninput)
      covmatrix = torch.diag_embed(sig2[batch_idx,comp,:]) # (Nbatch, Ninput, Ninput)
      sample = MultivariateNormal(loc,covmatrix).sample()

      #Circular dimensions are drawn from the von Mises instead, always in [-pi,pi)
      if self.circular_dims:
        circ = self.circular_dims
        kappa = 1.0/sig2[batch_idx,comp][:, circ]
        vm = torch.distributions.VonMises(loc[:, circ].cpu(), kappa.cpu()) #rejection sampler, run on cpu
        sample[:, circ] = vm.sample().to(sample.device)
      return sample

  @torch.no_grad()
  def generate(self, out_dimensions, c=None):
      device = next(self.parameters()).device
      if c is not None:
        c = c.to(device)
      seq=torch.zeros(out_dimensions[0],1,out_dimensions[2],device=device)
      steps=out_dimensions[1]
      ninputs=out_dimensions[-1]
      active = torch.ones(out_dimensions[0], dtype=torch.bool, device=device) #which elements are active

      for _ in range(steps):
          pred = self.forward(seq, c) #get the alpha,mu,sigma values

          if self.multi_loss:
            pred,stop = pred
            stop_prob = torch.sigmoid(stop[:, -1])
            finished = stop_prob > torch.rand(out_dimensions[0], device=device) #stop jet if prob > random-uniform
            active = active & ~finished

          #Take the last nconst and sample it
          next_pred=self.sample_mixture(pred[:,-1], ninputs).unsqueeze(dim=1)
          next_pred = torch.where(active[:, None, None], next_pred, torch.full_like(next_pred, self.pad_value)) #But first check if active, otherwise pad
          seq = torch.cat([seq, next_pred], dim=1) #append it

      return seq[:,1:,:]

class model_autoregressive_tree_MDN(model_autoregressive_transformer_MDN):
  """
  Auto-regressive MDN transformer over full Lund trees. Each token is a depth-first preorder node [features..., split],
  see helpers_lundtree. The next node's features are a gaussian mixture (only learned for splitting nodes) and the
  stop head predicts whether it splits. Generation follows the tree grammar: every node has zero or two children,
  the root always splits, and no tree exceeds the sequence length.
  The tokens are [features..., context..., split], where the context of the next node (helpers_lundtree.CONTEXT_NAMES)
  is an input only. Generation tracks it, decoding each delta_R relative to its parent's bound.
  """
  def __init__(self, input_dim, cond_dim=0, n_mix=25, embed_dim=256, num_heads=2, num_layers=2, ff_dim=512, n_register=0, max_range=None, pad_value=-1, circular_dims=None):
      #The mixture models the node features, the stop head becomes the split head
      config = _init_config(locals())  # constructor arguments: rebuild with build_model()
      n_context=len(helpers_lundtree.CONTEXT_NAMES)
      super(model_autoregressive_tree_MDN, self).__init__(input_dim-1-n_context, cond_dim, n_mix=n_mix, embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, ff_dim=ff_dim, n_register=n_register, multi_loss=True, max_range=max_range, pad_value=pad_value, circular_dims=circular_dims)
      self.config = config  #the parent constructors overwrite it with their own (reduced) arguments
      self.n_context=n_context

      #The input token also carries the split flag
      self.embed = nn.Sequential(nn.Linear(input_dim, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))

  def nll_loss(self, inputs, targets, pad_mask=None, lambda_bce=1.0):
    params,split_logits=inputs
    split=targets[..., -1]
    if pad_mask is None:
      pad_mask = split == self.pad_value

    #Mixture nll only for splitting nodes, leaves carry no features
    log_prob = self.mixture_log_prob(params, targets[..., :self.input_dim])
    loss_reg = -log_prob.masked_fill(pad_mask | (split != 1), 0.0)

    # BCE for the split flag of every real node
    loss_fn2 = nn.BCEWithLogitsLoss(reduction='none') #expects logits
    loss_bce = loss_fn2(split_logits, (split == 1).float()).masked_fill(pad_mask, 0.0)

    return loss_reg + lambda_bce*loss_bce #[B,C]

  @torch.no_grad()
  def generate(self, out_dimensions, c=None):
      device = next(self.parameters()).device
      if c is not None:
        c = c.to(device)
      nbatch, steps, ntoken = out_dimensions
      seq=torch.zeros(nbatch,1,ntoken,device=device)
      builder = helpers_lundtree.TreeBuilder(nbatch, steps, pad_value=self.pad_value) #tree grammar and context of the next node

      for step in range(steps):
          if builder.done():
            pad = torch.full((nbatch, steps-step, ntoken), float(self.pad_value), device=device)
            seq = torch.cat([seq, pad], dim=1)
            break

          params,split_logits = self.forward(seq, c)
          features = self.sample_mixture(params[:,-1], self.input_dim)
          split = torch.bernoulli(torch.sigmoid(split_logits[:,-1])).bool()

          token = builder.step(features.cpu().numpy(), split.cpu().numpy())
          token = torch.as_tensor(token, dtype=seq.dtype, device=device)
          seq = torch.cat([seq, token[:,None,:]], dim=1) #append it

      return seq[:,1:,:]

# ---------------------------------------------------------------------
# CNF (Continous Normalizing Flow)
# ---------------------------------------------------------------------
def hutch_trace(f, z, eps):
  """
  Hutchinson trace estimator for divergence: tr(df/dt) approx E_p(epsilon){epsilon*df/ft*epilson} for gaussian vector noise epislone
  f: [B, D], x requires_grad=True
  returns: [B]
  """
  v = (f * eps).sum()
  grad = torch.autograd.grad(
        outputs=v,
        inputs=z,
        #grad_outputs=eps,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
  return (grad * eps)

class CNFDynamics(nn.Module):
  """
  A minimal CNF using RK4 integration + Hutchinson trace estimator.
  This avoids external dependencies (torchdiffeq), and is enough to get a working CNF mode.
  """
  def __init__(self, x_dim, c_dim, hidden_dim, time_dim, steps):
    super().__init__()
    self.x_dim = x_dim
    self.c_dim = c_dim
    self.hidden_dim = hidden_dim

    self.vf = VectorFieldNN(x_dim, c_dim, hidden_dim=hidden_dim, time_dim=time_dim)

    self.steps = steps
    self.register_buffer("time_grid", torch.linspace(0, 1, steps+1))

  def forward(self, x):
    """
    Compute log p(z | c) by integrating backward from x -> z (base)
    Evolution:  z_0                 = int_t_1^t_0 f(z, t)*dt      with z(t_1) = x
                log(p(x))-log(p(z)) = int_t_1^t_0 -tr( df/dt )*dt with log(p(x))-log(p(z(t_1)=0
    x: [B, D]
    c:  [B, C]
    """
    device, dtype = x.device, x.dtype
    t = self.time_grid.to(device=device, dtype=dtype)

    #Intital values: x=0 and prob difference is zero, re-use the eps for numerical speed-up
    x = x.requires_grad_(True)
    delta_logp = torch.zeros(x.shape, device=device, dtype=dtype)
    eps=torch.randn_like(x)

    # integrate backward
    dt=1/self.steps
    for k in range(len(t) - 1, 0, -1):
      k1 = self.vf(x, t[k])
      k2 = self.vf(x + 0.5 * dt * k1, t[k] + 0.5 * dt)
      k3 = self.vf(x + 0.5 * dt * k2, t[k] + 0.5 * dt)
      k4 = self.vf(x + dt * k3, t[k] + dt)
      x = x - dt * (k1 + 2*k2 + 2*k3 + k4)/6
      #x = x - dt * f  

      f = self.vf(x, t[k])
      div = hutch_trace(f, x, eps)  # divergence estimate
      delta_logp = delta_logp + dt * div  #log(p(x_{k_1}))= log(p(x_{k_1})) + tr(df/dx)*df
    z = x

    # standard normal base log prob
    logp0 = ( -0.5 * z**2 - 0.5 * torch.log( torch.tensor( 2.0 * torch.pi, device=z.device)))

    #want to minimize the nll_loss: log(p(x)) ~ log(p(z_0)) - delta_log(p) #note our delta_logp si flipped sign since inverse int direction before
    return logp0 - delta_logp

  @torch.no_grad()
  def generate(self, batch_size, c=None):
    """
    Sample x ~ p(z|c) by sampling z~N(0,I) and integrating forward.
    c: [B, C]
    returns x [B, D]
    """
    device = next(self.parameters()).device
    #dtype=c.dtype

    t = self.time_grid.to(device=device)
    z = torch.randn(batch_size, self.x_dim, device=device,)

    # integrate forward: x_{k+1} = x_k + dt * f(t_k, x_k, c)
    dt=1/self.steps
    for k in range(0, len(t) - 1):
      k1 = self.vf(z, t[k])
      k2 = self.vf(z + 0.5 * dt * k1, t[k] + 0.5 * dt)
      k3 = self.vf(z + 0.5 * dt * k2, t[k] + 0.5 * dt)
      k4 = self.vf(z + dt * k3, t[k] + dt)
      z = z + dt * ( k1 + 2*k2 + 2*k3 + k4) / 6.0

      #f = self.vf(z, t[k], c)
      #z = z + dt * f
    x=z

    return x

class model_CNF(nn.Module):
  """
  Transformer context encoder + CNF head for conditional density p(x_{t+1} | x_{<=t}).
  This produces a likelihood-based model (harder constraints require bounded transforms; CNF itself is on R^D).
  """
  def __init__(self, input_dim, embed_dim=256, num_heads=1, num_layers=2, ff_dim=128, cnf_hidden=128, steps=25, time_dim=64):
    config = _init_config(locals())  # constructor arguments: rebuild with build_model()
    super().__init__()
    self.config = config
    self.input_dim = input_dim
    self.embed_dim = embed_dim

    #FIXME
    # same embedding + transformer encoder as the autoregression model
    #self.embed = nn.Linear(input_dim, embed_dim)
    #encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, dropout=0.1, batch_first=True)
    #self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

    # project hidden -> context vector for CNF
    #self.ctx = nn.Linear(embed_dim, embed_dim)

    #remove steps
    self.cnf = CNFDynamics(x_dim=input_dim, c_dim=0, hidden_dim=cnf_hidden, steps=steps, time_dim=time_dim)

  def forward(self, x):
    x=x.view(x.shape[0], -1)

    # Safe forward for debugging / torchinfo; does NOT compute likelihood.
    t = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
    return self.cnf.vf(x, t)

  def nll_loss(self, x):
    x=x.view(x.shape[0], -1)
    return -self.cnf(x)

  @torch.no_grad()
  def generate(self, out_dimensions):

    samples=self.cnf.generate(batch_size=out_dimensions[0])
    samples = samples.view(out_dimensions)
    return samples

# ---------------------------------------------------------------------
# Flow matching
# ---------------------------------------------------------------------
class FlowMatching(nn.Module):
    """
    Code running the full flow mathing algorithm
      c              [B, c_dim] per-jet conditioning (summed with the multiplicity N embedding)
      token_context  [B, n_max, token_context_dim] per-token conditioning, e.g. the shape of each Lund-tree node
    """
    def __init__(self, n_feat, n_max, c_dim, hidden_dim, time_dim, Nembed_dim, steps, architecture, num_heads, num_layers, ff_dim, n_register, positional=False, token_context_dim=0):
        super().__init__()

        self.n_feat=n_feat
        self.n_max=n_max
        self.steps=steps
        self.architecture = architecture
        self.c_dim=c_dim
        self.Nembed_dim=Nembed_dim

        #Get the vector field prediction v
        if self.architecture == "mlp":
            self.vf=VectorFieldNN(z_dim=n_feat*n_max, c_dim=c_dim+Nembed_dim+token_context_dim*n_max, hidden_dim=hidden_dim, time_dim=time_dim)
            #self.vf=VectorFieldNN(z_dim=n_feat*n_max, c_dim=hidden_dim+Nembed_dim, hidden_dim=hidden_dim, time_dim=time_dim)
        elif self.architecture == "transformer":
            #Will put both the N and c condtioners into same embedding dim as the flow
            if Nembed_dim>0: Nembed_dim=hidden_dim 
            self.cond_embed = nn.Sequential(nn.Linear(c_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.vf=VectorFieldTrans(n_feat=n_feat, n_max=n_max, embed_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers, ff_dim=ff_dim, time_dim=time_dim, n_register=n_register, positional=positional)
            #Per-token conditioning (token_context_dim values per token) into the same embedding
            if token_context_dim>0:
                self.context_embed = nn.Sequential(nn.Linear(token_context_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

        #Set the timegrid
        self.register_buffer("time_grid", torch.linspace(0,1,steps+1))

        #Set the multiplicity embedding
        if Nembed_dim>0:
            #self.n_emb = nn.Embedding(n_max + 1, Nembed_dim)
            self.n_emb = N_MLP_Embed(n_max, Nembed_dim)

    def _get_conditions_kwargs(self, c, N, valid, token_context=None):
        conds={}
        if self.architecture == "mlp":
            if self.c_dim>0 and self.Nembed_dim>0:
                conds["c"]=torch.cat([c,self.n_emb(N)],dim=1)
            elif self.Nembed_dim>0:
                conds["c"]=self.n_emb(N)
            elif self.c_dim>0:
                conds["c"]=c
            if token_context is not None:
                conds["c"]=torch.cat([conds["c"], token_context.flatten(1)],dim=1) if "c" in conds else token_context.flatten(1)
        if self.architecture == "transformer":
            #The per-jet conditionings (c and the multiplicity N) sum into one embedding
            if self.c_dim>0:
                conds["c"]=self.cond_embed(c)
            if self.Nembed_dim>0:
                conds["c"]=conds["c"]+self.n_emb(N) if "c" in conds else self.n_emb(N)
            if token_context is not None:
                conds["token_context"]=self.context_embed(token_context)
            conds["valid"]=valid.squeeze(-1).bool() # [B, n_max, 1] -> [B, n_max]

        return conds

    def forward(self, x, t, c=None, N=None, valid=None, token_context=None):

        #Set conditions
        conds=self._get_conditions_kwargs(c,N,valid,token_context)

        #Get the vector field at this position, time, and condition
        p_xt=self.vf(x,t,**conds)
        return p_xt

    def loss(self, x1, c=None, N=None, valid=None, token_context=None):
        device=x1.device

        #sample the original gaussian and a random time
        x1 = x1 * valid
        x0=torch.randn_like(x1)* valid 
        t=torch.rand(x1.shape[0],1,device=device)

        # probability path at time t
        if self.architecture == "transformer":
            xt=(1-t[:,:,None])*x0+t[:,:,None]*x1 #everything of dimension [B, n_max, n_features]
        else:
            xt=(1-t)*x0+t*x1 #everything of dimension [B, n_max*n_features]

        #sigma=1e-4
        #eps=torch.randn_like(x1)
        #xt=(1-(1-sigma)*t)*x0+t*x1+sigma*eps

        # target velocity for rectified flow
        u=x1-x0

        #Get the prediction at time t
        pred=self.forward(xt,t,c,N,valid,token_context)

        #Get the loss term, masking the others to zero
        se = ((pred - u) ** 2) * valid

        # mean over valid entries per jet (ignoring the masked zero), so jets with many constituents don't dominate
        dims = tuple(range(1, se.ndim)) #smart way to decide whether is in [B, n_max*n_feat] or [B, n_max, n_feat] in two setups
        n_valid = valid.expand_as(se).sum(dim=dims).clamp(min=1)
        return se.sum(dim=dims) / n_valid

    @torch.no_grad()
    def generate(self, batch_size, c=None, valid=None, N=None, token_context=None):
        device=next(self.parameters()).device

        #Get the intial x_0 distribution
        if self.architecture == "transformer":
            x=torch.randn(batch_size, self.n_max,self.n_feat, device=device) * valid
        else:
            x=torch.randn(batch_size, self.n_max*self.n_feat, device=device) * valid

        #make the time grid
        t=self.time_grid.to(device)

        #make the condtions and embeddings
        conds=self._get_conditions_kwargs(c,N,valid,token_context)

        #push forward x_0 to x_1 via RK4 algorith and the learned velocity
        dt=1/self.steps
        for k in range(len(t)-1):
            k1=self.vf(x, t[k], **conds) * valid
            k2=self.vf(x+0.5*dt*k1, t[k]+0.5*dt, **conds) * valid
            k3=self.vf(x+0.5*dt*k2, t[k]+0.5*dt, **conds) * valid
            k4=self.vf(x+dt*k3, t[k]+dt, **conds) * valid

            x=x+dt*(k1+2*k2+2*k3+k4)/6

        return x * valid

class model_tree_shape(nn.Module):
    """
    Auto-regressive model of the shape of a Lund tree, p(shape|c) = prod_i p(split_i | split_<i, c). The shape of a node is
    [split, log1p_depth, is_soft_child] (SHAPE_DIM), where the depth and softness are the first two context columns and follow from
    the earlier split flags alone. The input token of node i is [split flag of node i-1, log1p_depth, is_soft_child of node i]
    (the root starts from zeros). Generation follows the tree grammar with a helpers_lundtree.TreeBuilder.
    """
    SHAPE_DIM = 3

    def __init__(self, cond_dim=0, embed_dim=128, num_heads=2, num_layers=2, ff_dim=256):
        super().__init__()
        self.cond_dim=cond_dim

        #Same blocks as the auto-regressive transformer, with additive conditioning
        self.embed = nn.Sequential(nn.Linear(self.SHAPE_DIM, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        if cond_dim>0:
            self.cond_embed = nn.Sequential(nn.Linear(cond_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        encoder_layer=nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.split_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, 1))

    @staticmethod
    def shape_inputs(shape):
        """node shapes [B, L, 3] = [split, log1p_depth, is_soft_child] -> inputs [split of the previous node, log1p_depth, is_soft_child]"""
        previous = F.pad(shape[:, :-1, :1], (0, 0, 1, 0))
        return torch.cat([previous, shape[..., 1:]], dim=-1)

    def forward(self, x, c=None):
        h = self.embed(x)
        if self.cond_dim>0:
            h = h + self.cond_embed(c).unsqueeze(1)
        causal_mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device), diagonal=1).bool()
        return self.split_head(self.encoder(h, mask=causal_mask)).squeeze(-1) #split logits [B, L]

    def bce_loss(self, shape, c=None, pad_mask=None):
        """BCE of the split flags averaged over the real nodes of each tree [B]"""
        logits = self.forward(self.shape_inputs(shape), c)
        bce = F.binary_cross_entropy_with_logits(logits, (shape[..., 0] == 1).float(), reduction="none").masked_fill(pad_mask, 0.0)
        return bce.sum(dim=-1) / (~pad_mask).sum(dim=-1).clamp(min=1)

    @torch.no_grad()
    def generate(self, n, n_max, c=None, pad_value=-1):
        """Sample n tree shapes -> model tokens [n, n_max, F+Ncontext+1] with zero features (only the depth and softness of the context are meaningful)"""
        device = next(self.parameters()).device
        nfeat = len(helpers_lundtree.SPLIT_FEATURE_NAMES)
        builder = helpers_lundtree.TreeBuilder(n, n_max, pad_value)
        x = torch.zeros(n, 1, self.SHAPE_DIM, device=device) #the root: depth 0 on the hard branch
        for _ in range(n_max):
            if builder.done():
                break
            split = torch.bernoulli(torch.sigmoid(self.forward(x, c)[:, -1])).bool()
            token = torch.as_tensor(builder.step(np.zeros((n, nfeat)), split.cpu().numpy()), dtype=x.dtype, device=device)
            x = torch.cat([x, torch.cat([token[:, -1:], token[:, nfeat:nfeat+2]], dim=-1)[:, None]], dim=1) #this split, the next node's depth and softness
        return builder.tokens(n_max)

class model_FM(nn.Module):
    """
    Flow matching model using rectified linear flows.
    Attempt to learn the vector field from p_0 to p_1 (aka data) by MSE.
    As opposed to try to learn the whole flow from 0->1 at once from CNF instead assume rectified linear flow p(x|t,z=(x_0,x_1))=delta((1-t)*x_0 + t*x_1)
    for intermediate t and train for intermediate time as well. The flow is then u=x_1-x_0 (which is time and intermediate x independent!)

    Wrapper around the full FlowMatching class right now, layer of abstraction if want to add conditoning later

    With lund_tree the inputs are full Lund-tree tokens [features..., context..., split] (see helpers_lundtree). The tree shape
    replaces the multiplicity: p(x, shape|c) = p(shape|c) p(x|shape, c), with p(shape|c) the auto-regressive model_tree_shape over
    the split flags. The flow learns the node features conditioned per node on its shape [split, log1p_depth, is_soft_child], and the
    transformer gets a position embedding since the preorder matters. Generation samples the shape, then the features, and
    rebuilds the tokens with a helpers_lundtree.TreeBuilder, which also recomputes the context.
    """
    def __init__(self, input_shape, cond_shape, hidden_dim=128, time_dim=64, Nembed_dim=16, steps=50, multi_loss=False, pad_value=-1, architecture="mlp", num_heads=2, num_layers=2, ff_dim=512, n_register=4, lund_tree=False):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super().__init__()
        self.config = config

        self.n_max=input_shape[1]
        self.n_feat=input_shape[2]
        self.c_dim=cond_shape[-1]
        self.pad_value=pad_value
        self.multi_loss=multi_loss
        self.fitted=False
        self.architecture=architecture
        self.lund_tree=lund_tree

        if self.lund_tree:
            self.n_feat=len(helpers_lundtree.SPLIT_FEATURE_NAMES) #the flow learns the node features, the context follows from the tree
            self.multi_loss=multi_loss=True #the number of nodes varies per tree

            # p(shape|c): the tree shape replaces p(N) (and fixes N), its per-node [split, log1p_depth, is_soft_child] condition the flow
            self.shape_model = model_tree_shape(cond_dim=self.c_dim, embed_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers, ff_dim=ff_dim)
            Nembed_dim=0
        elif self.multi_loss:
            # p(N): learn multiplicity via a categorical paramater from N = 0 ... n_max . Can also make it conditional p(N|c) if N vary across class and pt
            if self.c_dim > 0:
                self.count_head = nn.Sequential(nn.Linear(self.c_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, self.n_max + 1),)
            else:
                self.count_logits = nn.Parameter(torch.zeros(self.n_max + 1))
        else:
            Nembed_dim=0

        #NOTE: in MLP setup input is dimension # [B, Nconst*Nfeat] while in transformer # [B, Nconst, Nfeat]
        self.fm=FlowMatching(n_feat=self.n_feat, n_max=self.n_max, c_dim=self.c_dim, hidden_dim=hidden_dim, time_dim=time_dim, Nembed_dim=Nembed_dim, steps=steps, architecture=self.architecture, num_heads=num_heads, num_layers=num_layers, ff_dim=ff_dim, n_register=n_register, positional=self.lund_tree, token_context_dim=model_tree_shape.SHAPE_DIM if self.lund_tree else 0) # learn density estimation p(X|c) or p(x|N,c) depeding if Nembed_dim provided,

    def _count_logits(self, c, B):
        if self.c_dim > 0:
            return self.count_head(c)                 # [B, n_max+1]
        return self.count_logits[None].expand(B, -1)  # same as before

    def _empty_valid(self, shape, device):
        if self.architecture=="mlp":
            valid=torch.ones([shape[0],shape[1]*shape[2]], device=device)
        else:
            valid=torch.ones([shape[0],shape[1]], device=device)
        return valid

    def _expand_valid(self, valid_c):
        """valid_c: [B, n_max] float (1 = real constituent). Returns the architecture-specific shape."""
        if self.architecture == "mlp":
            return valid_c.repeat_interleave(self.n_feat, dim=1)   # [B, n_max*n_feat]
        return valid_c[:, :, None]                                  # [B, n_max, 1]

    def _flow_inputs(self, x, pad_mask=None):
        """
        Lund trees: the node features, the pad mask from the split flag, and the shape of each node [split, log1p_depth, is_soft_child].
        The context of node i is stored with node i-1, so it is shifted by one (the root is at depth 0 on the hard branch).
        """
        if not self.lund_tree:
            return x, pad_mask, None
        if pad_mask is None:
            pad_mask = x[..., -1] == self.pad_value
        depth_soft = F.pad(x[:, :-1, self.n_feat:self.n_feat+2], (0, 0, 1, 0))
        return x[..., :self.n_feat].contiguous(), pad_mask, torch.cat([x[..., -1:], depth_soft], dim=-1)

    @torch.no_grad()
    def fit_count_prior(self, N_train, smoothing=0.0, freeze=False):
        """
        fit the mulitplicity logits right to data
        """
        counts = torch.bincount(N_train, minlength=self.n_max + 1).float() + smoothing
        self.count_logits.copy_(counts.clamp(min=1e-12).log())
        if freeze: self.count_logits.requires_grad_(False)
        self.fitted=True

    def forward(self, x, c=None, pad_mask=None):
        x, pad_mask, shape = self._flow_inputs(x, pad_mask)
        if self.architecture=="mlp":
            x=x.view(x.shape[0], -1)
        t=torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)

        #Count mulitplicity and put mask in right size
        if self.multi_loss:
            valid = (~pad_mask).float() #[B, Nconst]
            N = valid.sum(dim=-1).long() #count number of non-pad entries
        else: 
            valid=self._empty_valid(x.shape,x.device)
            N = None
        valid = self._expand_valid(valid)

        return self.fm(x, t, c, N, valid, shape)

    def mse_loss(self, x, c=None, pad_mask=None, lambda_ce=1.0):
        x, pad_mask, shape = self._flow_inputs(x, pad_mask)
        if self.architecture=="mlp":
            x=x.view(x.shape[0], -1)

        if self.multi_loss:

            #Count mulitplicity and put mask in right size
            valid = (~pad_mask).float() #[B, Nconst]
            N = valid.sum(dim=-1).long() #count number of non-pad entries
            #if not self.fitted: self.fit_count_prior(N)
            valid = self._expand_valid(valid)

            #Number of predictions loss p(N), for Lund trees the tree shape p(shape|c)
            if self.lund_tree:
                count_loss = self.shape_model.bce_loss(shape, c, pad_mask)
            else:
                Npred=self._count_logits(c, x.shape[0])
                count_loss = F.cross_entropy(Npred, N, reduction="none")  #Number of predictions loss p(N)

            #Flow matching loss p(x|c, N) or p(x|c, shape)
            FM_loss=self.fm.loss(x, c, N, valid, shape) #[Nbatch, Nconst*Nfeat]

            return FM_loss.sum()+lambda_ce*count_loss.sum()
        else:
            valid=self._empty_valid(x.shape,x.device)
            valid = self._expand_valid(valid)
            N=None
            return self.fm.loss(x, c, N, valid).sum()

    @torch.no_grad()
    def generate(self, out_dimensions, c=None):

        if self.lund_tree:
            #Sample the tree shape, then the node features conditioned on it, and rebuild the tokens with their context
            device = next(self.parameters()).device
            shape_tokens = torch.as_tensor(self.shape_model.generate(out_dimensions[0], self.n_max, c, self.pad_value), device=device)
            _, pad_mask, shape = self._flow_inputs(shape_tokens)
            N = (~pad_mask).sum(dim=-1)
            valid = self._expand_valid((~pad_mask).float()).int()
            samples = self.fm.generate(out_dimensions[0], c, valid, N, shape)
            samples = samples.reshape(out_dimensions[0], self.n_max, self.n_feat).cpu().numpy()
            split = (shape[..., 0] == 1).cpu().numpy()
            builder = helpers_lundtree.TreeBuilder(len(samples), N.cpu().numpy(), self.pad_value)
            for index in range(self.n_max):
                builder.step(samples[:, index], split[:, index])
            return torch.as_tensor(builder.tokens(self.n_max), device=device).view(out_dimensions)

        if self.multi_loss:

            #Generate the number of predictions
            N = torch.distributions.Categorical(logits=self._count_logits(c,out_dimensions[0])).sample() #sample the N
            valid= torch.arange(self.n_max, device=N.device)[None, :] < N[:, None] #make mask which is true up to N and false after dim=[B, n_max]
            valid = self._expand_valid(valid).int()

            #Generate the samples
            samples=self.fm.generate(out_dimensions[0], c, valid, N)

            #Return the samples masked 
            samples = samples + (1 - valid) * self.pad_value #mask the output
            return samples.view(out_dimensions)

        else:
            #Generate the samples, all points are valid
            device = next(self.parameters()).device
            valid=self._empty_valid(out_dimensions,device)
            valid = self._expand_valid(valid).int()
            samples=self.fm.generate(out_dimensions[0], c, valid)
            return samples.view(out_dimensions)

# ---------------------------------------------------------------------
# Custom vanilla Normlazing flows, better to use nflows package
# ---------------------------------------------------------------------
class realnvp_coupling_layer(nn.Module):
    def __init__(self, input_dim, latent_dim, mask=None):
        super().__init__()

        #If you give it a mask, treats in 1-flow, otherwise splits into 2 halves manually
        if mask==None:
            self.half_dim = input_dim // 2
        else:
            self.half_dim = input_dim

        #make the scale and translation networks
        self.scale_net = nn.Sequential(nn.Linear(self.half_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, self.half_dim))
        self.translate_net = nn.Sequential(nn.Linear(self.half_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, self.half_dim))

        self.register_buffer("mask", mask)

    def forward(self, x):

        #forward coupling: z_1=x_1   z_2=x_2*exp(s(x_1)) + t(x_1)
        #jacobean is J=exp(s(x_1))
        if self.mask==None:
            x1 = x[:, :self.half_dim]
            x2 = x[:, self.half_dim:]

            s = 2.0 * torch.tanh(self.scale_net(x1))
            t = self.translate_net(x1)

            z2 = x2 * torch.exp(torch.clamp(s,-5,5)) + t
            z = torch.cat([x1, z2], dim=1)
            log_det = s.sum(dim=1)
            return z, log_det, s

        else:
            x_mask = x * self.mask
            s = 2.0 * torch.tanh(self.scale_net(x_mask)) #- x_mask # Scale
            t = self.translate_net(x_mask) #- x_mask # Translation
            z = x_mask + (1 - self.mask) * (x * torch.exp(torch.clamp(s,-5,5)) + t)
            log_det = torch.sum(s * (1 - self.mask), dim=1)  # Log determinant

            return z, log_det, s

    def inverse(self, z):

        #Inverse is simple as well: x_1=z_1   x_2= (y_2-t(y_1))*exp(-s(y_1))
        if self.mask==None:
            z1 = z[:, :self.half_dim]
            z2 = z[:, self.half_dim:]

            s = 2.0 * torch.tanh(self.scale_net(z1))
            t = self.translate_net(z1)

            x2 = (z2 - t) * torch.exp(-s)
            x = torch.cat([z1, x2], dim=1)
            return x
        else:
            z_mask = z * self.mask
            s = 2.0 * torch.tanh(self.scale_net(z_mask)) #+ z_mask
            t = self.translate_net(z_mask) #+  z_mask
            x = z_mask + (1-self.mask)*(z - t)*torch.exp(-s)
            return x

class FlowBatchNorm(nn.Module):

    def __init__(self, feature_dim, eps=1e-5):
        super().__init__()

        #cap the sigma if needed
        self.eps = eps

        #learned parameters
        self.gamma = nn.Parameter(torch.zeros(1, 1, feature_dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, feature_dim))

    def forward(self, x):

        """
        x: (B,O,F)
        """
        B, O, F = x.shape

        mean = x.mean(dim=[0,1], keepdim=True)
        var = x.var(dim=[0,1], keepdim=True)

        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        y = torch.exp(self.gamma) * x_hat + self.beta

        log_det = O * self.gamma.sum()
        return y, log_det

    def inverse(self, y):

        mean = y.mean(dim=[0,1], keepdim=True)
        var = y.var(dim=[0,1], keepdim=True)

        x_hat = (y - self.beta) * torch.exp(-self.gamma)
        x = x_hat * torch.sqrt(var + self.eps) + mean

        return x

class model_normalizing_flow_custom(nn.Module):
    def __init__(self, input_dim, num_flows=10, latent_dim=256, doMask=True, doBatchNorm=False):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super().__init__()
        self.config = config

        self.input_dim = input_dim
        self.doMask = doMask
        self.doBatchNorm=doBatchNorm

        #Make alternating mask and add in flow layers
        if self.doMask:
            masks = [torch.ones(self.input_dim) for _ in range(num_flows)]
            for ii in range(num_flows):
                masks[ii][::2] = 0 #Every second
                #for jj in range(len(masks)//2): #every pair
                #    masks[ii][4*jj]=0
                #    masks[ii][4*jj+1]=0
                if ii%2==0: masks[ii]=1-masks[ii]
                print("Mask",ii,masks[ii], (masks[ii] == 0).sum())
            self.layers = nn.ModuleList([ realnvp_coupling_layer(input_dim,latent_dim,masks[ii]) for ii in range(num_flows) ])
        else:
            self.layers = nn.ModuleList([ realnvp_coupling_layer(input_dim,latent_dim) for ii in range(num_flows) ])

        self.norms = nn.ModuleList([ FlowBatchNorm(input_dim) for _ in range(num_flows) ])

    def forward(self, x):
        log_det_total = 0
        l2_norm=0
        z = x

        #loop over all the flow layers,  p(z)= p(f_1^{-1}(f_2^{-1}(...(x)))) |det J_1 + det J_2 +....|
        for layer,norm in zip(self.layers,self.norms):
            z, log_det, s = layer(z)
            if self.doBatchNorm: #if batchnorm make sure to also propage this transform
                z, log_det2 = norm(z)
                log_det_total+=log_det2
            if not self.doMask: #if alternating then flip dimension every layer
                z = torch.flip(z, dims=[1]) 
            log_det_total += log_det
            l2_norm+=s.pow(2) #Store a L2 regulator for the sclae

        return z, log_det_total, l2_norm

    def inverse(self, z):
        x = z

        #Go backwards through the layers
        for layer,norm in reversed(list(zip(self.layers,self.norms))):
            if not self.doMask:
                x = torch.flip(x, dims=[1]) # flip dimensions after each layer
            if self.doBatchNorm:
                x = norm.inverse(x)
            x = layer.inverse(x)

        return x

    def nll_loss(self, x):
        #if  p(z)= p(z)= p(f_1^{-1}(f_2^{-1}(...(x)))) |det J_1 + det J_2 +....|
        #then nll = \sum -0.5(z_i^2 + log(2pi)) - |det J_i|
        z, log_det, l2_norm = self.forward(x)
        log_pz = -0.5 * (z.pow(2) + torch.log(torch.tensor(2 * torch.pi)) ).sum(dim=1)
        return -log_pz - log_det + 1e-4*l2_norm.sum(dim=1)

    @torch.no_grad()
    def generate(self,out_dimensions):
        with torch.no_grad():
            z = torch.randn(out_dimensions[0],out_dimensions[1]*out_dimensions[2])
            samples = self.inverse(z)
            samples = samples.view(out_dimensions)
            return samples

# ---------------------------------------------------------------------
# Normalizing flows
# ---------------------------------------------------------------------
class StableScaleNet(nn.Module): #just a clamped mlp
    def __init__(self, dim, hidden):
        super().__init__()

        self.net = nf.nets.MLP([dim, hidden, hidden, dim], init_zeros=True,)

    def forward(self, x):
        # Clamp scaling factors to 2sigma
        return 2.0 * torch.tanh(self.net(x))

class model_normalizing_flow(nn.Module): #Using normflows package
    #Normalizing flows, if have a invertible function x=f(z), and z~Gaus(z) then p(z)=p(f^{-1}(x)) |det J| (aka change of variables). Can compose multiple function together in a flow and the only thing to keep track is the composed final function f=f_1\cdotf_2... and the prod of the jacobian detetermints. Trick is then using neural networks to learn the functions, but make sure everything invertible
    def __init__(self, input_dim, num_flows=10, latent_dim=256, flow_type="neuralspline_coupling"):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super().__init__()
        self.config = config

        self.input_dim=input_dim

        # Base distribution
        base = nf.distributions.base.DiagGaussian(input_dim)

        flows = []
        for i in range(num_flows):
            #RealNVP: flips between update half the data with learned affine-connections (y=s(theta_1)*x+t(theta_2)) which are easy to invert. Learns the whole density p(x_1,x_2,...)
            if flow_type=="realnvp":
                # Alternating binary mask, swaps every layer
                mask = self.create_realnvp_mask(i)

                # scale/translation network
                #s_net = nf.nets.MLP([input_dim, latent_dim, latent_dim, input_dim], init_zeros=True)
                s_net = StableScaleNet(input_dim, latent_dim) #just a tanh clamp on output to 2sigma
                t_net = nf.nets.MLP([input_dim, latent_dim, latent_dim, input_dim], init_zeros=True)

                # RealNVP coupling layer
                #flows.append(nf.flows.ActNorm(self.input_dim))
                flows.append(nf.flows.MaskedAffineFlow(mask, t_net, s_net))
                #flows.append(nf.flows.ActNorm(self.input_dim))
            
            #Masked Autoregressive Flow: Applies a causal mask via MADE so that learns a product of conditionals on previous p(x_1,x_2,...)=prod p(x_i|p_{x<i}). Each of the transforms is still a affine, but input is all preceeding inputs (via mask) as opposed to half the input
            elif flow_type=="maf":
                num_blocks = 2
                #flows += [nf.flows.ActNorm(input_dim)]
                flows += [nf.flows.MaskedAffineAutoregressive(features=input_dim, hidden_features=latent_dim, num_blocks=2)]
                #flows += [nf.flows.LULinearPermute(input_dim)]
                #flows.append(nf.flows.MaskedAffineAutoregressive(features=input_dim, hidden_features=latent_dim, num_blocks=2))
                #flows.append(nf.flows.LULinearPermute(input_dim))

            #For both above, replaces the learned linear transform, with a ratio of two quadratic splites
            elif flow_type=="neuralspline_coupling":
                hidden_layers = 2 #depth of the MLP, latent_dim is its width
                num_bins = 8 #how many spline segments are used, bigger means more fine-tuned curves
                tail_bound = 3.0 #after this range makes linear transform, changes the impact of tails
                flows += [nf.flows.CoupledRationalQuadraticSpline(num_input_channels=input_dim, num_blocks=hidden_layers, num_hidden_channels=latent_dim, num_bins=num_bins, tail_bound=tail_bound)]
                flows += [nf.flows.LULinearPermute(input_dim)] #learned invertible linear transforms (y=Wx, with W learned) from glow, which gives better permitations of the coupling layers
            elif flow_type=="neuralspline_autoregressive":
                hidden_layers = 2
                num_bins = 8
                tail_bound = 3.0
                flows += [nf.flows.AutoregressiveRationalQuadraticSpline(num_input_channels=input_dim, num_blocks=hidden_layers, num_hidden_channels=latent_dim, num_bins=num_bins, tail_bound=tail_bound)]
                flows += [nf.flows.LULinearPermute(input_dim)]

        # Full normalizing flow model
        self.flow = nf.NormalizingFlow(base, flows)

    def create_realnvp_mask(self, layer_idx):
        mask = torch.zeros(self.input_dim)
        if layer_idx % 2 == 0: mask[::2] = 1.0
        else: mask[1::2] = 1.0
        return mask

    def forward(self, x):
        """
        Compute log probability of data.
        """
        x=x.view(x.shape[0], -1)
        return self.flow.log_prob(x)

    def nll_loss(self, x):
        """
        Compute log likelihood.
        """
        x=x.view(x.shape[0], -1)
        return -self.flow.log_prob(x)

    def generate(self, out_dimensions):
        """
        Generate samples.
        """
        samples, log_prob = self.flow.sample(out_dimensions[0])
        return samples.view(out_dimensions)

# ---------------------------------------------------------------------
# Diffusion model like DDPM/DDIM
# ---------------------------------------------------------------------
class DiffusionMLP(nn.Module):
    """
    Simple MLP noise predictor for diffusion. Learning cumulative added noise epsilon(x_{t-1}, t)
    """
    def __init__(self, input_dim, hidden_dim, time_dim, time_steps):
        super().__init__()

        self.time_dim = time_dim

        self.mlp = nn.Sequential(nn.Linear(input_dim + time_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, input_dim),)
        self.time_emb = Sinusoidal_Time_Embedding(time_dim, max_period=time_steps, unit_interval=False)

    def forward(self, x, t):
        """
        x: (B, D)
        t: (B,) integer timesteps
        """

        #Add the time-info, either linear time-step or sinusioidal time conditioner
        t_emb = self.time_emb(t.float().unsqueeze(-1))

        h = torch.cat([x, t_emb], dim=-1)

        return self.mlp(h)

class model_diffusion(nn.Module):
    """
    Basic DDPM-style diffusion model

    Consider diffusion/forward processa s function compostion   q(x_{1:T}|x_0)=prod^T q(x_t|x_{t-1})                where q(x_t|x_{t-1})=Gaus(sqrt(1-beta_t),beta_t))
    and allows a closed form at step t                          q(x_t|x_0)=Gaus(sqrt(baralpha_t)*x0,1-baralpha_t)    where alpha_t=1-beta_t and baralpha_t=prod^t alpha_t
    We can also re-paramtrize this as                           q(x_t|x_0)=sqrt(baralpha_t)*x0+(1-baralpha_t)*epsilon for epsilon=Gaus(0,1)
    Note need increasing noise beta_1 < beta_2 < ...

    The reverse process is only defined when condtioned on x_0  q(x_{t-1}|x_t,x_0)=Gaus(tildemu_t(x_t,x_0),tildebeta_t)    with complicated expresions for tildemu and tildebeta
    Want to learn reverse process                               p_theta(x_{0:T})=p(x_0) prod^T p_theta(x_{t_1}|x_t)      where p(x_{t-1}|x_t)=Gaus(mu_theta(x_t,t),beta_t^2)
    Note setting the covariance matrix to beta_t^2 is a choice
    Throught some tricky math, solution is to maximize D_KL(q(x_{t-1}|x_t,x_0)||p(x_{t-1}|x_t)) which is a simplification of E|-log(p_theta(x_{0:T})/q(x_{1:T}|x_0))|
    With a bunch of simplifications can show the loss is        L=E_x0,t,epsilon|epsilon-epsilon_theta((baralpha_t)*x0+(1-baralpha_t)*epsilon, t )|^2

    Update rules is                             x_{t-1}=1/sqrtalpha_t(x_t - (1-alpha_t)/(sqrt(1-baralpha_t))*epsilon_theta) + sqrt(beta)*z    where z=Gaus(0,1)

    In DDIM update rules is determinitistic     x_{t_1}= sqrt(alpha_{t-1}) hat x_0 + sqrt(1-alpha_{t-1})*epsilon_theta   where x_0=sqrt(alpha_{t-1}/alpha_t)*(x_t-sqrt(1-alpha_t)*epsilon_theta)
        
    """
    def __init__(self, input_dim, hidden_dim=256, time_dim=64, time_steps=1000, beta_start=1e-4, beta_end=2e-2, mode="DDPM", sample_time_steps=100):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super().__init__()
        self.config = config

        self.input_dim = input_dim
        self.time_steps = time_steps
        self.sample_time_steps = sample_time_steps
        self.mode      = mode

        # Noise predictor network
        self.epsilon_model = DiffusionMLP(input_dim=input_dim, hidden_dim=hidden_dim, time_dim=time_dim, time_steps=time_steps)

        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, time_steps)

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        # Register buffers so they move with model.to(device)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

    # --------------------------------------------------------
    # Forward diffusion process q(x_t | x_0)
    # --------------------------------------------------------
    def q_sample(self, x0, t):
        """
        Add noise to clean samples.
        """

        #Random gaussian noise
        noise = torch.randn_like(x0)

        #Cumulated values to this time-step
        sqrt_alpha_bar_t = torch.sqrt(self.alpha_bar[t].unsqueeze(-1))
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1-self.alpha_bar[t].unsqueeze(-1))

        #q(x_t|x_0)=sqrt(baralpha_t)*x0+(1-baralpha_t)*epsilon for epsilon=Gaus(0,1)
        xt = (sqrt_alpha_bar_t * x0 +sqrt_one_minus_alpha_bar_t * noise)

        return xt, noise

    # --------------------------------------------------------
    # Training objective
    # --------------------------------------------------------
    def forward(self, x):
        """
        Compute diffusion training loss.
        """

        batch_size = x.shape[0]
        device = x.device
        x=x.view(batch_size, -1)

        # Random timestep per sample in [0, timesteps-1]
        t = torch.randint(0, self.time_steps, (batch_size,), device=device,)

        # Add noise to the sample
        xt, noise = self.q_sample(x, t)

        # Predict cumultant noise
        noise_pred = self.epsilon_model(xt, t)

        # Standard DDPM objective |\epsilon-\epsilon_theta|
        loss = F.mse_loss(noise_pred, noise, reduction='none')

        return loss

    def mse_loss(self, x):
        """
        Kept for API compatibility with flow model
        """
        x=x.view(x.shape[0], -1)
        return self.forward(x)

    # --------------------------------------------------------
    # Reverse diffusion sampling
    # --------------------------------------------------------
    @torch.no_grad()
    def generate(self, out_dimensions):
        """
        Generate samples via reverse diffusion.
        """

        batch_size = out_dimensions[0]
        device = self.betas.device

        #Sample from final gaussian space x_T~N(0,I) 
        x = torch.randn(batch_size, self.input_dim, device=device,)

        #Reverse loop over timesteps [timesteps-1, 0], and update
        for t in reversed(range(self.sample_time_steps)):

            #Get the injected noise beta/alpha
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long,)
            beta_t = self.betas[t]
            alpha_t = self.alphas[t]
            alpha_bar_t = self.alpha_bar[t]

            # Predict noise
            epsilon_theta = self.epsilon_model(x, t_batch)

            if self.mode=="DDPM":
                # DDPM reverse step
                # x_{t-1}=1/\sqrt\alpha_t(x_t - (1-\alpha_t)/(sqrt(1-\bar\alpha_t))*\epsilon_theta) + \sqrt(\beta)*z where z=Gaus(0,1)
                coef1 = 1.0 / torch.sqrt(alpha_t)
                coef2 = ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t))
                mean = coef1 * (x - coef2 * epsilon_theta)

                #if t>0 add the random noise to sample
                if t > 0:
                    noise = torch.randn_like(x)
                    sigma = torch.sqrt(beta_t)
                    x = mean + sigma * noise
                #else just start the process
                else:
                    x = mean

            elif self.mode=="DDIM":
                # DDIM reverse step
                # x_{t_1}= sqrt(alpha_{t-1}) hatx_0 + sqrt(1-alpha_{t-1})*epsilon_theta   where hatx_0=(x_t-sqrt(1-alpha_t)*epsilon_theta)/sqrt(alpha_t)
                x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * epsilon_theta) / torch.sqrt(alpha_bar_t)

                if t == 0:  #first denoise step has alpha=1
                    alpha_tm1 = torch.ones_like(alpha_bar_t)
                else:
                    alpha_tm1 = self.alpha_bar[t-1]
                x = (torch.sqrt(alpha_tm1) * x0_pred + torch.sqrt(1 - alpha_tm1) * epsilon_theta)

        return x.view(out_dimensions)

# ---------------------------------------------------------------------
# Score based stochastic differntial equation
# ---------------------------------------------------------------------
class ScoreNet(nn.Module): #Same as DiffusionMLP above!
    def __init__(self, input_dim, hidden_dim, time_dim):
        super().__init__()

        self.net = nn.Sequential(nn.Linear(input_dim + time_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, input_dim),)

        self.time_emb = Sinusoidal_Time_Embedding(time_dim)

    def forward(self, x, t):

        t_emb = self.time_emb(t.float().unsqueeze(-1))
        h = torch.cat([x, t_emb], dim=-1)

        return self.net(h)

class model_score_SDE(nn.Module):
    """
    Learn the score-function via stochastic differential equation (variance preserving form)
    Whole model is              dx=f(x,t)dt+g(t)dw      for Weiner process w
    We denote  p_t(x) is the density of x(t)
    Reverse process is then     dx=(f(x,t)-g(t)^2 nabla_x log(p_t(x)) )dt+g(t)dw   for reverse time and reverse dw

    Train network to learn score via loss L= E_x,t( lambda(t)*|s(x(t),t) - nabla_x log(p_{0t}(x(t)|x(0)))|^2 ) for transition probability p_{0t}(x(t)|x(0))=Gauss which is very good approximation of p_t(x)

    The variance-preserving (DDPM not score-based) appoarach models: x_t=sqrt(1-beta_t)*x_{t-1}+sqrt(beta_t)*epsilon
    hence                       dx=0.5beta(t)x*dt+sqrt(beta(t))*dw
    
    The cumulative solutions follows:           x_t=alpha(t)*x_0+sigma(t)*epsilon
    Where:  alpha(t)=exp(-0.5 int_0^t beta(s) ds    (by solving ODE ignoreing noise)
            sigma(t)=sqrt(1-alpha(t))               (same as in discrete version where alpha(t) is like sqrt(bar alpha))
    and so p_{0t}(x(t)|x(0))=Gaus(x_t|alpha_t*x0,sigma_t) and nabla_x log(p_{0t}) = -epsilon/sigma(t)
    DDPM use lambda(t)=sigma_t^2 in loss which results in loss of L=|epsilon_theta-epsilon| since training gives s(x,t)=-epsilon_theta(x,t)/sigma(t)
    """

    def __init__(self, input_dim, hidden_dim=256, time_dim=64, beta_min=0.1, beta_max=20.0, mode="sde"):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super().__init__()
        self.config = config

        #Will use linear beta scheduler
        self.beta_min = beta_min
        self.beta_max = beta_max

        self.score_model = ScoreNet(input_dim=input_dim, hidden_dim=hidden_dim, time_dim=time_dim)

        self.mode=mode
        self.input_dim = input_dim

    def marginal_prob(self, x0, t):

        #Use linear schedule: beta(t)=beta_min+t*(beta_max - beta_min)
        #alpha alpha(t)=exp(-0.5 int_0^t beta(s) ds
        alpha = torch.exp(-0.25 * (self.beta_max - self.beta_min) * t**2 - 0.5 * self.beta_min * t)

        #x_t=alpha(t)*x_0+sigma(t)*epsilon
        mean    = alpha.unsqueeze(-1) * x0
        sigma   = torch.sqrt(1.0 - alpha**2)
        epsilon = torch.randn_like(x0)

        #Return each component
        return mean, sigma, epsilon

    def forward(self, x0):

        B = x0.shape[0]
        device = x0.device 
        x0=x0.view(B, -1)

        #Avoid t=0 in case sigma->0
        eps=1e-5
        t = eps + (1 - eps) * torch.rand(B, device=device)

        #Derive x_t=alpha(t)*x_0+sigma(t)*epsilon
        mean, sigma, epsilon = self.marginal_prob(x0, t)
        xt = mean + sigma.unsqueeze(-1) * epsilon

        #Get s(x,t)
        score = self.score_model(xt, t)

        '''
        #Loss is sigma**2 |s(x,t)-eps/sigma|         score-matching
        target = -epsilon / sigma.unsqueeze(-1)
        loss = (sigma[:, None]**2 * (score - target)**2).mean()
        '''

        #Loss is |epsilon_theta-eps|        diffusion
        target = -epsilon
        pred = sigma[:, None] * score
        loss = F.mse_loss(pred, target,reduction="none")

        return loss

    def mse_loss(self, x0):
        x0=x0.view(x0.shape[0], -1)
        return self.forward(x0)

    @torch.no_grad()
    def generate(self, out_dimensions, num_steps=1000,):
        """
        Run Euler–Maruyama forward numerical integration
        dx=(-0.5beta(t)-beta(t) nabla_x log(p_t(x)) )dt + sqrt(beta(t)) dw
        """

        batch_size = out_dimensions[0]

        device = next(self.parameters()).device
        x = torch.randn(batch_size, self.input_dim, device=device,)

        #Loop over timesteps
        dt = -1.0 / num_steps
        for i in range(num_steps):

            #backwards time
            t = torch.ones(batch_size, device=device) * (1 - i / num_steps)
            beta_t = (self.beta_min + t * (self.beta_max - self.beta_min))

            #Score = nabla_x log(p_t(x))  
            score = self.score_model(x, t)

            #If solving via stoachatsic equation
            if self.mode=="sde":
                #Drift-term = (-0.5beta(t)-beta(t) nabla_x log(p_t(x)) )
                drift = (-0.5 * beta_t.unsqueeze(-1) * x - beta_t.unsqueeze(-1) * score)

                #diffusion term=sqrt(beta(t))
                diffusion = torch.sqrt(beta_t)

                #numericallu intergate via Euler–Maruyama 
                z = torch.randn_like(x)
                x = (x + drift * dt + diffusion.unsqueeze(-1) * torch.sqrt(torch.abs(torch.tensor(dt))) * z)

            #or solving determinisitically
            elif self.mode=="ode":
                #Drift-term = (-0.5beta(t)-0.5*beta(t) nabla_x log(p_t(x)) )
                drift = (-0.5 * beta_t.unsqueeze(-1) * x - 0.5 * beta_t.unsqueeze(-1) * score)

                #numerically intergate via Euler
                x = (x + drift * dt )

        return x.view(out_dimensions)

# ---------------------------------------------------------------------
# GPT style next-token-prediction transformer
# ---------------------------------------------------------------------
class model_gpt_transformer(nn.Module):

    def __init__(self, tokenizer, n_const, cond_dim=0, embed_dim=256, num_heads=2, num_layers=2, ff_dim=512, n_register=0, temperature=1.0, top_k=None):
        config = _init_config(locals())  # constructor arguments: rebuild with build_model()
        super(model_gpt_transformer, self).__init__()
        if isinstance(tokenizer, dict):  # rebuilt from a checkpoint config, weights come from the state dict
            tokenizer = models_vqvae.ConstituentVQVAE(**tokenizer)
        config["tokenizer"] = tokenizer.config
        self.config = config

        self.K, self.Q, self.N, self.n_feat = tokenizer.K, tokenizer.Q, n_const, tokenizer.F
        self.pad_value = tokenizer.pad_value
        self.cond_dim = cond_dim
        self.embed_dim = embed_dim
        self.n_register = n_register
        self.temperature = temperature
        self.top_k = top_k

        # Frozen tokenizer: only used to decode generated codes (its weights are stored in the checkpoint too)
        self.tokenizer = tokenizer
        for p in self.tokenizer.parameters():
            p.requires_grad_(False)
        self.tokenizer.eval()

        # Vocabulary
        self.n_code_tokens = self.K * self.Q
        self.EOS, self.PAD, self.BOS = self.n_code_tokens, self.n_code_tokens + 1, self.n_code_tokens + 2
        self.seq_len = 1 + self.N * self.Q  # model input length (start token + body); targets add the EOS

        # Token + position embedding (positions matter: they carry the constituent index and RVQ level)
        self.embed = nn.Embedding(self.n_code_tokens + 3, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Lund trees: the per-token conditioning token_context is the context of each node (helpers_lundtree.CONTEXT_NAMES, which
        # follows from the earlier nodes), embedded and added to its tokens as the MDN-tree gets it as input. c stays the per-jet conditioning
        self.token_context_dim = len(helpers_lundtree.CONTEXT_NAMES) if tokenizer.input_format == "lundtree" else 0
        if self.token_context_dim > 0:
            self.context_embed = nn.Sequential(nn.Linear(self.token_context_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        # Transformer block, same as model_autoregressive_transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head over codes + EOS
        self.head = nn.Linear(embed_dim, self.n_code_tokens + 1)

        # Conditional embedding, the vector [pt, eta, phi, m, N] is log-transformed and standardised first
        if cond_dim > 0:
            self.cond_embed = nn.Sequential(nn.Linear(cond_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
            self.register_buffer("cond_mean", torch.zeros(cond_dim))
            self.register_buffer("cond_std", torch.ones(cond_dim))

        # Register tokens
        if self.n_register > 0:
            self.registers = nn.Parameter(torch.zeros(1, self.n_register, embed_dim))
            nn.init.trunc_normal_(self.registers, std=0.02)

    # never update the tokenizer (EMA codebook) or use dropout in it
    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    # Conditioning
    @staticmethod
    def _cond_transform(c):
        c = c.float().clone()
        c[:, 0] = torch.log(c[:, 0].clamp_min(1e-8))   # pt
        if c.shape[1] > 3:
            c[:, 3] = torch.log1p(c[:, 3].clamp_min(0))  # mass
        return c

    @torch.no_grad()
    def fit_cond_normalisation(self, cond):
        c = self._cond_transform(torch.as_tensor(cond))
        self.cond_mean.copy_(c.mean(0).to(self.cond_mean.device))
        self.cond_std.copy_(c.std(0).clamp_min(1e-6).to(self.cond_std.device))

    # Sequences
    def encode_sequence(self, codes):
        """codes (B, N, Q) long, -1 = padded -> token ids (B, seq_len + 1)."""
        B, N = codes.shape[0], codes.shape[1]
        offset = torch.arange(self.Q, device=codes.device) * self.K
        tok = torch.where(codes >= 0, codes + offset, torch.full_like(codes, self.PAD)).reshape(B, -1)
        seq = torch.full((B, 1 + N * self.Q + 1), self.PAD, dtype=torch.long, device=codes.device)
        seq[:, 0] = self.BOS
        seq[:, 1:1 + N * self.Q] = tok
        n_real = (codes[..., 0] >= 0).sum(1)
        seq[torch.arange(B, device=codes.device), 1 + n_real * self.Q] = self.EOS
        return seq

    def _token_context_per_position(self, token_context, L):
        """
        Per-node token_context [B, N, Ncontext], stored with each node as that of the next node -> [B, L, Ncontext] per input
        position p: the context of the node it predicts, node p//Q, which is stored with node p//Q-1 (zeros for the root)
        """
        own = F.pad(token_context, (0, 0, 1, 0))
        node = (torch.arange(L, device=token_context.device) // self.Q).clamp(max=own.shape[1] - 1)
        return own[:, node]

    def forward(self, x, c=None, token_context=None):
        """x (B, L) token ids, c (B, cond_dim) per-jet conditioning, token_context (B, N, Ncontext) per-node conditioning of Lund trees"""
        B, L = x.shape  # (batch, seq_len) token ids

        h = self.embed(x) + self.pos_embed[:, :L]
        if self.token_context_dim > 0:
            h = h + self.context_embed(self._token_context_per_position(token_context, L))
        if self.cond_dim > 0:
            # Prefix conditioning, replace the start-token embedding with the conditioned token
            ce = self.cond_embed((self._cond_transform(c) - self.cond_mean) / self.cond_std).unsqueeze(1)
            h = torch.cat([ce + self.pos_embed[:, :1], h[:, 1:]], dim=1)

        if self.n_register > 0:
            reg = self.registers.expand(B, self.n_register, -1)
            h = torch.cat([h[:, :1], reg, h[:, 1:]], dim=1)  # (B, 1+R+L-1, E)

        # Causal mask; start token and registers fully attend each other
        Lr = L + self.n_register
        causal_mask = torch.triu(torch.ones(Lr, Lr, device=x.device), diagonal=1).bool()
        if self.n_register > 0:
            causal_mask[:self.n_register + 1, :self.n_register + 1] = False

        encoded = self.encoder(h, mask=causal_mask)
        if self.n_register > 0:
            encoded = torch.cat([encoded[:, :1], encoded[:, 1 + self.n_register:]], dim=1)  # drop registers
        return self.head(self.norm(encoded))  # (B, L, K*Q + 1)

    def ce_loss(self, logits, targets):
        """Per-token cross-entropy (B, L), zero where the target is PAD."""
        return F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=self.PAD, reduction="none")

    # Generation
    def _allowed(self, pos, device):
        """Allowed output tokens when predicting body position pos (0-based)."""
        allowed = torch.zeros(self.n_code_tokens + 1, dtype=torch.bool, device=device)
        if pos == self.N * self.Q:
            allowed[self.EOS] = True
            return allowed
        q = pos % self.Q
        allowed[q * self.K:(q + 1) * self.K] = True  # right RVQ level for this position
        if q == 0:
            allowed[self.EOS] = True  # can only stop at a constituent boundary
        return allowed

    @torch.no_grad()
    def generate_codes(self, n, c=None, n_max=None, temperature=None, top_k=None, min_const=1, builder=None):
        """Sample n jets -> codes (n, n_max, Q), -1 where padded. A helpers_lundtree.TreeBuilder makes the sequences follow the tree grammar."""
        device = next(self.parameters()).device
        n_max = self.N if n_max is None else min(n_max, self.N)
        temperature = self.temperature if temperature is None else temperature
        top_k = self.top_k if top_k is None else top_k
        if c is not None:
            c = c.to(device)

        seq = torch.full((n, 1), self.BOS, dtype=torch.long, device=device)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        last = n_max * self.Q
        offset = torch.arange(self.Q, device=device) * self.K
        nfeat = len(helpers_lundtree.SPLIT_FEATURE_NAMES)
        token_context = torch.zeros(n, n_max, self.token_context_dim, device=device) if self.token_context_dim > 0 else None
        if builder is not None: #every leaf is the same input (zero features and split flag), so it always has the same codes
            leaf = self.tokenizer.encode(torch.zeros(1, 1, self.n_feat, device=device), torch.zeros(1, 1, dtype=torch.bool, device=device))[0, 0]
        for pos in range(last + 1):
            #Lund trees: each completed node is decoded and follows the tree grammar, it splits unless it has the leaf codes (exact,
            #unlike the decoded split flag), and its token holds the token_context of the next node
            if builder is not None and pos % self.Q == 0 and pos > 0:
                node_codes = seq[:, -self.Q:] - offset
                node_codes = torch.where(node_codes < self.K, node_codes, -1)
                node = self.tokenizer.decode(node_codes[:, None]).cpu().numpy()[:, 0]
                token = builder.step(node[:, :-1], (node_codes != leaf).any(-1).cpu().numpy())
                if token_context is not None:
                    token_context[:, pos // self.Q - 1] = torch.as_tensor(token[:, nfeat:nfeat+self.token_context_dim], device=device)

            logits = self.forward(seq, c, token_context)[:, -1] / max(temperature, 1e-6)
            allowed = self._allowed(pos, device)
            if pos == last:
                allowed[:] = False
                allowed[self.EOS] = True
            if pos < min_const * self.Q:
                allowed[self.EOS] = False
            logits = logits.masked_fill(~allowed, float("-inf"))

            #Lund trees: the jet ends exactly when its tree is complete
            if builder is not None and pos % self.Q == 0:
                complete = torch.as_tensor(builder.pending == 0, device=device)
                eos_only = torch.full_like(logits, float("-inf"))
                eos_only[:, self.EOS] = 0.0
                logits[:, self.EOS] = float("-inf")
                logits = torch.where(complete[:, None], eos_only, logits)
            if top_k:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(-1)
            done = done | (nxt == self.EOS)
            if pos == last or done.all():
                break
            nxt = torch.where(done, torch.full_like(nxt, self.PAD), nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)

        body = seq[:, 1:]
        body = torch.cat([body, torch.full((n, last - body.shape[1]), self.PAD, device=device)], 1)
        codes = body.reshape(n, n_max, self.Q)
        offset = torch.arange(self.Q, device=device) * self.K
        codes = torch.where(codes < self.n_code_tokens, codes - offset, torch.full_like(codes, -1))
        incomplete = (codes < 0).any(-1, keepdim=True)  # a constituent counts only if all its levels exist
        return torch.where(incomplete, torch.full_like(codes, -1), codes)

    @torch.no_grad()
    def generate(self, out_dimensions, c=None):
        """out_dimensions (B, N, F) -> (B, N, F) pre-processed features, pad_value where padded."""
        B, N_out, F_out = int(out_dimensions[0]), int(out_dimensions[1]), int(out_dimensions[2])
        lund_tree = self.tokenizer.input_format == "lundtree"  # tokenizer decodes [features..., split] of each node
        if F_out != self.n_feat and not lund_tree:
            raise ValueError(f"requested {F_out} features, tokenizer decodes {self.n_feat}")
        if self.cond_dim > 0 and c is None:
            raise ValueError("conditional VQGPT model: generate() needs the jet conditioning c")
        builder = helpers_lundtree.TreeBuilder(B, min(N_out, self.N), self.pad_value) if lund_tree else None
        codes = self.generate_codes(B, c, n_max=N_out, builder=builder)
        if lund_tree:  # tree tokens [features..., context..., split], built node by node in generate_codes
            return torch.as_tensor(builder.tokens(N_out), device=codes.device)
        X = self.tokenizer.decode(codes)  # (B, n, F), pad_value in padded slots
        if X.shape[1] < N_out:
            X = torch.cat([X, torch.full((B, N_out - X.shape[1], F_out), float(self.pad_value), device=X.device)], 1)
        return X

# ---------------------------------------------------------------------
# Build a model from its stored config (checkpoint loading / restarting)
# ---------------------------------------------------------------------
def build_model(architecture, config):
    """
    Build a model from its constructor arguments, e.g. a checkpoint's
        build_model(checkpoint["architecture"], checkpoint["model_config"])
    then load the weights with model.load_state_dict(checkpoint["model_state_dict"]).
    """
    architectures_dict = {
        "Transformer": model_autoregressive_transformer,
        "MDN": model_autoregressive_transformer_MDN,
        "MDN-tree":model_autoregressive_tree_MDN,
        "CNF": model_CNF,
        "FM": model_FM,
        "NF": model_normalizing_flow,
        "Diffusion": model_diffusion,
        "SDE": model_score_SDE,
        "VQGPT": model_gpt_transformer,
    }
    return architectures_dict[architecture](**config)
