import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tokenizer import Tokenizer
import random
from utils import *

device= torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("data/Harry_potter.txt", "r", encoding="utf-8") as file:
    text = file.read()
print(text[:10])
tokenizer=Tokenizer(text)
vocab_size=tokenizer.vocab_size

d_model=512
n_heads=8
dim_head=int(d_model//n_heads)
n_kv_heads=2
ratio=int(n_heads//n_kv_heads)
window_size=128
n_experts=6
n_active_experts=2
n_layers=4
max_seq_length=2048
top_k=5
top_p=0.8

def compute_all_arguments(dim_head,max_seq_length=max_seq_length,base=10000):   #returns a matrix of size (max_S,d_model) using outer product
    m=torch.arange(max_seq_length) #  m_i=i
    thetas=base**(-2*torch.arange(dim_head) /dim_head)                # theta_i= base**(-2(i-1)/d_model)  
    return torch.outer(m,thetas)  #tensor of size (max_S,d_model)

freqs=compute_all_arguments(dim_head).to(device)
cos=torch.cos(freqs)
sin=torch.sin(freqs)

def Rotary_positional_embedding(X,start_pos):     #apply rotation to tensor of shape B,S,d_model
    S=X.shape[2]
    slice_cos=cos[start_pos:start_pos+S,:]
    slice_sin=sin[start_pos:start_pos+S,:]
    X_pos,X_neg=X.chunk(2,dim=-1)      #chunk into two part along the dimension d_model    
    X_rot=torch.cat((-X_neg,X_pos),dim=-1)
    slice_cos=slice_cos[None,None,:,:]
    slice_sin=slice_sin[None,None,:,:]
    #print(slice_cos.shape)    #shape (S,dim_head)
    #print(X.shape)
    #print(X_rot.shape)        #shape (B,n_heads,S,d_head)
    return slice_cos*X+slice_sin*X_rot     #   apply rotation

class RMS_norm(nn.Module):
    def __init__(self,d_model,eps=1e-8):
        super().__init__()
        self.d_model=d_model
        self.eps=eps
        self.gamma=nn.Parameter(torch.ones(d_model)).to(device)

    def forward(self, X):    
        mean_sq = torch.mean(X**2, dim=-1, keepdim=True)     
        return X / torch.sqrt(mean_sq + self.eps) * self.gamma

class Mixture_of_experts(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.d_model=d_model
        self.n_experts=n_experts
        self.n_active_experts=n_active_experts
        self.gate=nn.Linear(d_model,n_experts).to(device)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d_model,d_model*4),nn.ReLU(), nn.Linear(4*d_model,d_model)).to(device) for _ in range (self.n_experts)])
        self.aux_loss = 0.0   #loss to make sure the model uses equally all the experts
    def forward(self,X):
        B,S,d_model=X.shape
        X=X.reshape(B*S,d_model)
        gating_logits=self.gate(X)   # B*S,n_experts

        router_probs = F.softmax(gating_logits, dim=-1) # (B*S, n_experts)
        probs, indices = torch.sort(gating_logits, dim=-1, descending=True)
        top_k_indices = indices[:, :self.n_active_experts]
        # Create hard assignment mask: 1.0 if expert was selected, 0.0 otherwise
        mask = torch.zeros(B*S, self.n_experts, device=X.device)
        mask.scatter_(1, top_k_indices, 1.0)
        f_i = mask.mean(dim=0)          # Fraction of tokens routed to each expert
        P_i = router_probs.mean(dim=0)
        self.aux_loss = (self.n_experts / self.n_active_experts) * torch.sum(f_i * P_i)

        top_k_logits = probs[:, :self.n_active_experts]
        top_k_probs = F.softmax(top_k_logits, dim=-1)
        
        output = torch.zeros_like(X)
        for i in range(self.n_experts):
            mask_i = (top_k_indices == i)
            if not mask_i.any():
                continue
            selected_tokens, k_idx = torch.where(mask_i)
            expert_input = X[selected_tokens]
            expert_weights = top_k_probs[selected_tokens, k_idx].unsqueeze(-1)
            proj = self.experts[i](expert_input)
            output[selected_tokens, :] += expert_weights * proj

        return output.reshape(B, S, d_model)

class GQA(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.d_model=d_model
        self.ratio=int(n_heads//n_kv_heads)
        self.WQ=nn.Linear(d_model,d_model).to(device)
        self.WK=nn.Linear(d_model,n_kv_heads*dim_head).to(device)
        self.WV=nn.Linear(d_model,n_kv_heads*dim_head).to(device)
        self.WO=nn.Linear(d_model,d_model).to(device)
        self.KV_cache=None
    def forward(self,X):   #KV cache of size (2,B,n_kv_heads,S,dim_kv_head)
        B,S,_=X.shape
        Q=self.WQ(X)   # size (B,S,d_model)  or (B,1,d_model)
        K=self.WK(X)   #size (B,S,n_kv_heads*dim_kv_head) or (B,1,n_kv_heads*dim_kv_head) 
        V=self.WV(X)   #size (B,S,n_kv_heads*dim_kv_head)  or (B,1,n_kv_heads*dim_kv_head)

        Q=Q.reshape(B,S,n_heads,dim_head).transpose(1,2)  # B,n_heads,S,dim_head
        K=K.reshape(B,S,n_kv_heads,dim_head).transpose(1,2) # B,n_kv_heads,S,dim_head
        V=V.reshape(B,S,n_kv_heads,dim_head).transpose(1,2)  # B,n_kv_heads,S,dim_head

        if self.KV_cache is not None:    #DECODING PHASE, X of size (B,1,d_model)
            K_cache=self.KV_cache[0,:,:,:,:]  # B,n_kv_heads,S,dim_kv_head
            V_cache=self.KV_cache[1,:,:,:,:]  # B,n_kv_heads,S,dim_kv_head
            K=torch.cat((K_cache,K),dim=2)
            V=torch.cat((V_cache,V),dim=2)  # B,n_kv_heads,S+1,dim_kv_head
            start_pos = K.shape[2] - S
            Q=Rotary_positional_embedding(Q,start_pos)
            K=Rotary_positional_embedding(K,start_pos)
        else:
            Q=Rotary_positional_embedding(Q,0)
            K=Rotary_positional_embedding(K,0)    #rotary positional embedding
            
        L=K.shape[2]   #past_len equals S+1 or S
        K=K.unsqueeze(0)
        V=V.unsqueeze(0)
        self.KV_cache=torch.cat((K,V),dim=0)  #save KV cache 2,B,n_kv_heads,S,dim_kv_head
        K=K.squeeze(0)
        V=V.squeeze(0)

        K=K.unsqueeze(2)  # B,n_kv_heads,1,S,dim_kv_head
        V=V.unsqueeze(2)  # B,n_kv_heads,1,S,dim_kv_head
        K=K.expand(B,n_kv_heads,ratio,L,dim_head)
        V=V.expand(B,n_kv_heads,ratio,L,dim_head)   #stack the K and V to match the dim of Q
        K=K.reshape(B,n_heads,L,dim_head)  
        V=V.reshape(B,n_heads,L,dim_head)
   
        # In decode, S=1 but L > 1. The mask must be shape (S, L), not (S, S).
        # We use absolute positions to correctly apply causal + sliding window masking.
        query_start_pos = L - S
        row = torch.arange(query_start_pos, L, device=X.device).unsqueeze(1)  # shape: (S, 1)
        col = torch.arange(L, device=X.device)                                # shape: (L,)

        mask = (row < col) | (row - col >= window_size) #Causal mask +Sliding window
        scores=Q@K.transpose(2,3)/np.sqrt(dim_head)   #size B,n_heads,S,S or B,n_heads,1,S+1
        scores=torch.masked_fill(scores,mask,-1e9)   #apply mask 
        scores=F.softmax(scores,dim=-1)@V     #B,n_heads,S,dim_head
        #print(scores.shape)
        if query_start_pos==0:
            scores=scores.transpose(1,2).reshape(B,L,d_model)  #B,S,d_model
        else:
            scores=scores.transpose(1,2).reshape(B,1,d_model)  #B,S,d_model
        output=self.WO(scores)   #B,S,d_model
        return output   #B,S,d_model

class Transformer_block(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.d_model=d_model
        self.moe=Mixture_of_experts(d_model)
        self.norm1=RMS_norm(d_model)
        self.norm2=RMS_norm(d_model)
        self.gqa=GQA(d_model)
    def forward(self,X):
        z=self.norm1.forward(X)   #RMS norm 
        z=self.gqa.forward(z) 
        z=z+X  # residual connection
        z1=self.norm2.forward(z)    # RMS norm
        z1=self.moe.forward(z1)    #mixture of experts
        z2=z1+z  #residual
        return z2
      
class LLM(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.d_model=d_model
        self.n_layers=n_layers
        self.layers=nn.ModuleList([Transformer_block(d_model) for _ in range(n_layers)])
        self.Embed=nn.Embedding(vocab_size,d_model).to(device)      #projects the latent dimension from vocab size to d_model
        self.head=nn.Linear(d_model,vocab_size).to(device)
        self.norm=RMS_norm(d_model)

    def forward(self,ids):   #ids is a list of integers, size (B,S) 
        cur_rpz=self.Embed(ids)    #size (B,S,d_model)
        for layer in self.layers:
            cur_rpz=layer.forward(cur_rpz)
        cur_rpz=self.norm.forward(cur_rpz)
        final_rpz=self.head(cur_rpz)     #size (B,S,vocab_size)
        return final_rpz

    def clear_cache(self):
        for transformer_block in self.layers:
            transformer_block.gqa.KV_cache=None
        pass

    def generate_tokens(self,text,method="argmax",max_tokens_to_generate=100): #method could be armax, top_k, or top_p sampling
        ids=torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(device)   #size (1,S)
        self.clear_cache()        #clear KV_cache first
        cur_rpz=self.forward(ids)   #size (1,S,d_model), prefill phase
        for _ in range(max_tokens_to_generate):
            next_token_logits=cur_rpz[:,-1,:]  # (1,vocab_size)
            if method=="argmax":
                next_token=torch.argmax(next_token_logits,dim=-1,keepdim=True)   #keep the most probable next token, greedy decoding
                #next token is size (B,1) or (1,1)
                ids=torch.cat((ids,next_token),dim=-1)
                cur_rpz=self.forward(next_token)   #take as input the next token, the context is stacked in the KV cache
            elif method=="top_k":
                logits = next_token_logits  # (B,vocab_size)
                top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)   # (B,top_k)
                # 2. Convert top k logits to probabilities
                top_k_probs = F.softmax(top_k_logits, dim=-1)    # (B,top_k)
                # 3. Sample a relative index (0 to k-1) and map it back to the true token ID
                sampled_relative_idx = torch.multinomial(top_k_probs, num_samples=1)   # (B,1)
                next_token = top_k_indices[sampled_relative_idx]  # ()
            elif method=="top_p":
                probs = F.softmax(next_token_logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift the indices to the right one position to keep the first token above threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                # Scatter back to original shape
                indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
                next_token_logits = next_token_logits.masked_fill(indices_to_remove, -float('Inf'))
                next_token = torch.multinomial(F.softmax(next_token_logits, dim=-1), num_samples=1)
                
            else:
                raise "INVALID METHOD OF SAMPLING"
            #next token is size (B,1) or (1,1)
            ids=torch.cat((ids,next_token),dim=-1)
            cur_rpz=self.forward(next_token)  #take as input the next token, the context is stacked in the KV cache
    
                
        return tokenizer.decode(ids.squeeze(0).tolist()) #convert ids in list of int, then decode

def train(model, text, epochs=1000, start_epoch=0, optimizer=None):
    model.clear_cache()
    criterion = nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=3e-4)
        
    for epoch in range(start_epoch, epochs):
        model.clear_cache()
        X, Y = get_batch(text,tokenizer) # each ids of size (B,S)
        B, S = X.shape[0], X.shape[1]
        
        optimizer.zero_grad()
        Y_pred = model.forward(X)  # size (B,S,vocab_size)
        Y_pred = Y_pred.reshape(B*S, tokenizer.vocab_size)
        Y = Y.reshape(B*S,)
   
        aux_loss = sum(layer.moe.aux_loss for layer in model.layers)  #loss for balancing the experts
        loss = criterion(Y_pred, Y) + 0.01 * aux_loss 
        loss.backward()
        optimizer.step()
        print(f"Epoch: {epoch}/{epochs}, Loss: {loss.item():.4f}, Aux Loss: {aux_loss.item():.4f}")
        
    return optimizer

model=LLM(d_model)
response=model.generate_tokens("Harry")
print(response)
# 1. Capture the optimizer returned by the train function
optimizer = train(model, text)

# 2. Pass the optimizer to save_checkpoint in the correct position
# (Assuming your utils.py signature is: def save_checkpoint(model, optimizer, filepath, epoch))
save_checkpoint(model, optimizer, "llm_weights.pth", epoch=0)

# 3. Test generation after loading/training
response = model.generate_tokens("Harry")
print(response)




        


