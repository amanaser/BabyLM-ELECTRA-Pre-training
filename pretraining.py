


import os
import torch
from pathlib import Path
from tqdm.auto import tqdm
from transformers import ElectraTokenizerFast, ElectraConfig, ElectraForMaskedLM
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import numpy as np
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device


# #### Tokenizer

tokenizer = ElectraTokenizerFast.from_pretrained("google/electra-small-discriminator")
tokenizer.save_pretrained("electra_tokenizer")


tokens = tokenizer('Hello, how are you?')
print(tokens)

tokenizer.decode(tokens['input_ids'])

for tok in tokens['input_ids']:
    print(tokenizer.decode(tok))


# #### Load and preprocess data

class Dataset(torch.utils.data.Dataset):
    """
    This class loads and preprocesses the given text data
    """
    def __init__(self, paths, tokenizer):
        """
        This function initialises the object. It takes the given paths and tokeniser.
        """
        self.paths = paths
        self.tokenizer = tokenizer
        print("reading {}".format(self.paths[0]))
        self.data = self.read_file(self.paths[0])
        self.current_file = 0
        self.offset = 0
        self.remaining = len(self.data)

    def __len__(self):
        """
        returns the length of the ds
        """
        return 10587561
    
    def read_file(self, path):
        """
        reads a given file
        """
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.read().split('\n')
        return lines

    def get_encodings(self, lines_all):
        """
        Creates encodings for a given text input
        """
        # tokenise all text 
        batch = self.tokenizer(lines_all, max_length=128, padding='max_length', truncation=True)

        # Ground Truth
        labels = torch.tensor(batch['input_ids'])
        # Attention Masks
        mask = torch.tensor(batch['attention_mask'])

        # Input to be masked
        input_ids = labels.detach().clone()
        rand = torch.rand(input_ids.shape)

        # with a probability of 15%, mask a given word, leave out CLS, SEP and PAD
        mask_arr = (rand < .15) * (input_ids != 0) * (input_ids != 2) * (input_ids != 3)
        # assign token 4 (=MASK)
        input_ids[mask_arr] = 4
        
        return {'input_ids':input_ids, 'attention_mask':mask, 'labels':labels}

    def __getitem__(self, i):
        """
        returns item i
        Note: do not use shuffling for this dataset
        """
        # if we have looked at all items in the file - take next
        if self.remaining == 0:
            self.offset += len(self.data)
            self.current_file += 1
            # if we are at the end of the dataset, start over again
            if self.current_file == len(self.paths):
                self.current_file = 0
            print("reading {}".format(self.paths[self.current_file]))
            self.data = self.read_file(self.paths[self.current_file])
            self.remaining = len(self.data)
        
        # reset offset when i is reset
        if i == 0:
            self.offset = 0
        
        self.remaining -= 1

        encodings = self.get_encodings(self.data[i - self.offset])

        return encodings


dataset = Dataset(paths = [str(x) for x in Path('./data/train_10M').glob('**/*.train')], tokenizer=tokenizer)
loader = torch.utils.data.DataLoader(dataset, batch_size=16)


sample = dataset[0]
sample


print("Tokenized Input IDs:", sample["input_ids"][:20])  # Print first 20 tokens
print("Decoded Text:", tokenizer.decode(sample["input_ids"]))  # Decode to verify correctness
print("Attention Mask:", sample["attention_mask"][:20])  # Print first 20 values


len(dataset)


sample = dataset[5]

# Extract input_ids, attention_mask, and labels
input_ids = sample["input_ids"]
attention_mask = sample["attention_mask"]
labels = sample["labels"]


# Print the original sentence (decoded)
decoded_input = tokenizer.decode(input_ids.tolist(), skip_special_tokens=True)
decoded_labels = tokenizer.decode(labels.tolist(), skip_special_tokens=True)

print("Original Text (Decoded from Labels):", decoded_labels)
print("Masked Text (Decoded from Input IDs):", decoded_input)
print("Attention Mask:", attention_mask.tolist())


# #### Test


i = iter(dataset)
for j in range(10):
    sample = next(i)
    
    input_ids = sample['input_ids']
    attention_masks = sample['attention_mask']
    labels = sample['labels']
    
    # check if the dimensions are right
    assert input_ids.shape[0] == (128)
    assert attention_masks.shape[0] == (128)
    assert labels.shape[0] == (128)
    
    # if the input ids are not masked, the labels are the same as the input ids
    assert np.array_equal(input_ids[input_ids != 4].numpy(),labels[input_ids != 4].numpy())
    # input ids are zero if the attention masks are zero
    assert np.all(input_ids[attention_masks == 0].numpy()==0)
    # check if input contains masked tokens (we can't guarantee this 100% but this will apply) most likely
    # assert np.any(input_ids.numpy() == 4)
print("Passed")


# #### Model


print("Vocabulary Size:", tokenizer.vocab_size)



config = ElectraConfig(
    vocab_size=30522,
    embedding_size=64,
    hidden_size=196,
    num_hidden_layers=18,
    num_attention_heads=4,
    intermediate_size=128,
    hidden_act="gelu",
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    max_position_embeddings=512,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
    pad_token_id=0,
    type_vocab_size=2,
    position_embedding_type="absolute",
    summary_activation="gelu",
    summary_last_dropout=0.1,
    summary_type="first",
    summary_use_proj=True,
    use_cache=True
)


config.save_pretrained("electra_tiny_config")




model = ElectraForMaskedLM(config)
model.to(device)


# #### Training the model


optim = AdamW(model.parameters(), lr=1e-4)


epochs = 10


for epoch in range(epochs):
    loop = tqdm(loader, leave=True)  # Training data loader
    
    # Set model to training mode
    model.train()
    losses = []
    
    for batch in loop:
        optim.zero_grad()
        
        # Move inputs and labels to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        
        # Compute loss
        loss = outputs.loss
        loss.backward()  # Backpropagation
        
        # Update model weights
        optim.step()
        
        # Output current loss
        loop.set_description(f'Epoch {epoch}')
        loop.set_postfix(loss=loss.item())
        losses.append(loss.item())
        
        # Free up memory
        del input_ids, attention_mask, labels
        
    # Evaluation loop
    # ... (removed for cleanliness, see pretraining.ipynb for full evaluation logic)

    print("Mean Training Loss:", np.mean(losses))

torch.save(model.state_dict(), "electra.bin")
config.to_json_file("config.json")

