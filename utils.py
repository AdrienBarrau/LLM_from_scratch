import torch
import random
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, optimizer, epoch, filepath="llm_checkpoint.pth"):
    """Saves model weights, optimizer state, and current epoch."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    }
    torch.save(checkpoint, filepath)
    print(f" Checkpoint successfully saved to {filepath}")

def load_checkpoint(model, optimizer, filepath="llm_checkpoint.pth"):
    """Loads model weights, optimizer state, and epoch for resuming training."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    print(f" Checkpoint loaded from {filepath}. Resuming from epoch {start_epoch}")
    return start_epoch




def get_batch(text,tokenizer,batch_size=128,seq_len=256):
    '''Output X and Y, ids of size (B,S) of random starting index'''
    n=len(text)
    ids=tokenizer.encode(text)  #convert text in list of integers
    random_start_idx=[random.randint(0,n-seq_len-1) for _ in range(batch_size)]  #random starting indices
    X=torch.tensor([[ids[i+idx] for i in range (seq_len)] for idx in random_start_idx])
    Y=torch.tensor([[ids[i+idx+1] for i in range (seq_len)] for idx in random_start_idx])  #decalage
    return X.to(device),Y.to(device)