import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import argparse
# --------------------------------------
# |           HYPERPARAMETERS          |
# --------------------------------------
g = torch.Generator().manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_digits = 3
block_size = 3*n_digits + 2
N = 10**6
batch_size = 64
n_embd = 64
num_heads = 4
n_layers = 2

max_iters = 10000
eval_interval = 100
eval_iters = 200
lr = 1e-3
dropout = 0.0
# --------------------------------------
chars = '0123456789+-='
vocab_size = len(chars)
stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for c,i in stoi.items()}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# CREATE DATASET
pairs = torch.randint(10**n_digits, (N,2), generator=g)
pairs = pairs.unique(dim=0)
pairs = pairs[torch.randperm(pairs.shape[0], generator=g)]

# SPLIT TO TRAIN AND VALIDATION SET
num_pairs = int(0.9*pairs.shape[0])
train_data = pairs[:num_pairs]
val_data = pairs[num_pairs:]

# BUILD X, Y
mask = torch.arange(block_size-n_digits-1)
def build_dataset(pairs):
    data = []
    for a,b in pairs.tolist():
        c = str(a+b).zfill(n_digits+1)[::-1]
        s = str(a).zfill(n_digits) + '+' + str(b).zfill(n_digits) + '=' + c
        data.append(encode(s))
        diff = a - b
        sign = '-' if diff < 0 else '+'
        c_sub = sign + str(abs(diff)).zfill(n_digits)[::-1]
        s_sub = str(a).zfill(n_digits) + '-' + str(b).zfill(n_digits) + '=' + c_sub
        data.append(encode(s_sub))
    data = torch.tensor(data, dtype=torch.long)
    X = data[:, :block_size]
    Y = data[:, 1:].index_fill(dim=1, index=mask, value=-1)
    return X.to(device), Y.to(device)

Xtr, Ytr = build_dataset(train_data)
Xval, Yval = build_dataset(val_data)

# GET BATCH
def get_batch(split):
    if split == 'train':
        x, y = Xtr, Ytr
    else:
        x, y = Xval, Yval
    
    ix = torch.randint(len(x), (batch_size,), device=device)
    return x[ix], y[ix]

# ESTIMATE LOSS
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out   
# -------------------------------------------------------------------------------------- #
# |                                      BUILD MODEL                                   |
# -------------------------------------------------------------------------------------- #
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, n_embd, bias=False) # W_k
        self.query = nn.Linear(n_embd, n_embd, bias=False) # W_q
        self.value = nn.Linear(n_embd, n_embd, bias=False) # W_v
        self.proj = nn.Linear(n_embd, n_embd)
        self.num_heads = num_heads
        self.head_size = head_size
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size, device=device)))
        self.dropout = nn.Dropout(dropout)
        self.store_att = False # set True only when you want to plot attention maps
        self.att = None
    def forward(self, x):
        B, T, _ = x.shape
        k = self.key(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2) # (B,num_heads,T,head_size)
        q = self.query(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)  # (B,num_heads,T,head_size)
        wei = q @ k.transpose(-1, -2) * (self.head_size)**-0.5 # (B, num_heads, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        if self.store_att:
            self.att = wei.detach().cpu() # GPU->CPU copy: skip it during training
        wei = self.dropout(wei)
        v = self.value(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        out = wei @ v # (B, num_heads, T, head_size)
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, n_embd)
        out  = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd,  n_embd),
            nn.Dropout(dropout)            
        )
    def forward(self, x):
        return self.network(x)

class Block(nn.Module):
    def __init__(self, n_embd, num_heads):
        super().__init__()
        head_size = n_embd // num_heads
        self.attention = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTaddition(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd, device=device)
        self.pos_embedding_table = nn.Embedding(block_size, n_embd, device=device)
        self.block = nn.Sequential(*[Block(n_embd, num_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
    def forward(self, tok_ids, targets=None):
        B, T = tok_ids.shape
        tok_emb = self.token_embedding_table(tok_ids)
        pos_emb = self.pos_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets, ignore_index=-1)
        return logits, loss
    
    def generate(self, input, eval=False):
        for _ in range(n_digits +1):
            logits, loss = self(input)
            # logits -> (B, T, vocab_size)
            logits = logits[:, -1, :] #(B, vocab_size)
            tok_next = logits.argmax(dim=-1, keepdim=True)
            input = torch.cat((input, tok_next), dim=1)
        return input
    
    @torch.no_grad()
    def evaluate(self):
        self.eval()
        X = Xval
        prompts = X[:, :2*n_digits +2]

        answer_digits = self.generate(prompts)

        place_add = 10 ** torch.arange(n_digits + 1, device=device) # tensor([1, 10, 100])
        answers = answer_digits[:, 2*n_digits+2:]
        pred_add = (answers*place_add).sum(dim=1) #(B,)
        valid_add = torch.all(answers.le(9), dim=1) # bool mask (B,)
        
        a, b = val_data[:, 0], val_data[:, 1]
        true_vals = torch.stack([a+b, a-b], dim=1).view(-1).to(device)
        
        is_sub = prompts[:, n_digits] == stoi['-']
        place_sub = 10 ** torch.arange(n_digits, device=device) # tensor([1, 10, 100]) if n_digits=3 
        mag_sub = (answers[:, 1:]*place_sub).sum(dim=1) # (B, )
        pred_sub = mag_sub * torch.where(answers[:, 0] == stoi['-'], -1, 1)
        valid_sub = ((answers[:, 0] == stoi['-']) | (answers[:, 0] == stoi['+'])) & torch.all(answers[:, 1:].le(9), dim=1)
        
        predicted = torch.where(is_sub, pred_sub, pred_add)
        valid_mask = torch.where(is_sub, valid_sub, valid_add)
        
        assert predicted.shape == valid_mask.shape == true_vals.shape, (predicted.shape, valid_mask.shape, true_vals.shape)
        correct = valid_mask & (predicted == true_vals)
        accuracy_all = correct.float().mean().item()
        accuracy_add = correct[~is_sub].float().mean().item()
        accuracy_sub = correct[is_sub].float().mean().item()
        return accuracy_all, accuracy_add, accuracy_sub

@torch.no_grad()
def result(model, a, b, func):
    assert func in ('+', '-'), "func must be '+' or '-'"
    assert 0 <= a < 10**n_digits and 0 <= b < 10**n_digits, f"inputs must have at most {n_digits} digits"
    prompt = str(a).zfill(n_digits) + func + str(b).zfill(n_digits) + '='
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    model.eval()
    out = model.generate(idx)
    answer = decode(out[0, 2*n_digits + 2:].tolist())       # e.g. '7530' or '-330'

    if func == '-':
        sign, digits = answer[0], answer[1:][::-1]           # '-', '033'
        if sign in '+-' and digits.isdigit():
            return int(digits) * (-1 if sign == '-' else 1)
    else:
        digits = answer[::-1]
        if digits.isdigit():
            return int(digits)
    return answer       


def train():
    model = GPTaddition()
    m = model.to(device)
    optimizer = torch.optim.Adam(m.parameters(), lr = lr)
    for iter in range(max_iters):
        if iter % eval_interval == 0:
            losses = estimate_loss(m)
            accuracy_all, accuracy_add, accuracy_sub = m.evaluate()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} | Accuracy: {accuracy_all:.4f} | Accuracy Add: {accuracy_add:.4f} | Accuracy Sub: {accuracy_sub:.4f}")
            
            if accuracy_all == 1.0:
                print('Model is trained')
                break
            m.train()
        xb, yb = get_batch('train')
        
        #evaluate the loss
        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), 'gpt_add_sub.pth')


def test():
    model = GPTaddition().to(device)
    model.load_state_dict(torch.load('gpt_add_sub.pth', map_location=device))
    model.eval()
    accuracy  = model.evaluate()
    print(f'Accuracy = {accuracy[0]:.3f}')

    for a, b in [(999, 1), (12, 345), (345, 12), (500, 500)]:
        for op in '+-':
            true = a + b if op == '+' else a - b
            print(f"{a}{op}{b} = {result(model, a, b, op)}  (true {true})")


# import matplotlib.pyplot as plt

# a, b = 1234, 5678
# s = str(a).zfill(n_digits) + '+' + str(b).zfill(n_digits) + '=' + str(a + b).zfill(n_digits + 1)[::-1]
# x = torch.tensor([encode(s)[:block_size]], device=device)     # (1, block_size)
# labels = list(s[:block_size])

# model.eval()
# with torch.no_grad():
#     model(x)

# layers = [blk.attention for blk in model.block]               # adjust to your attribute names
# fig, axes = plt.subplots(len(layers), num_heads, figsize=(3 * num_heads, 3 * len(layers)), squeeze=False)
# for l, attn in enumerate(layers):
#     for h in range(num_heads):
#         ax = axes[l, h]
#         ax.imshow(attn.att[0, h], cmap='viridis', vmin=0, vmax=1)
#         ax.set_xticks(range(len(labels)), labels, fontsize=7)
#         ax.set_yticks(range(len(labels)), labels, fontsize=7)
#         ax.set_title(f'layer {l} head {h}', fontsize=9)
# plt.tight_layout()
# plt.show()

def main(args):
    if args.mode == 'train':
        train()
    else:
        test()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'test'], default='train', required=True)
    args = parser.parse_args()
    main(args)