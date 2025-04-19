import csv
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def tokenize(caption):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", caption.lower())


# Vocabulary class
class Vocabulary:
    def __init__(self, threshold=5):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.threshold = threshold

    def __len__(self):
        return len(self.word2idx)

    def add_words(self, words):
        for word in words:
            if word not in self.word2idx:
                self.idx2word[len(self.word2idx)] = word
                self.word2idx[word] = len(self.word2idx)

    def build_vocab(self, captions):
        word_count = Counter(word for caption in captions for word in tokenize(caption))
        self.add_words(word for word, count in word_count.items() if count >= self.threshold)

    def encode_caption(self, caption):
        words = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in tokenize(caption)]
        return [self.word2idx['<SOS>'], *words, self.word2idx['<EOS>']]

    def decode_caption(self, indices):
        return ' '.join(self.idx2word.get(idx, '<UNK>') for idx in indices)


def read_captions(caption_file):
    """Read the Flickr8k file, with the columns image and caption. Returns {image: [captions]}."""
    captions = {}
    with open(caption_file, newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            captions.setdefault(row['image'].strip(), []).append(row['caption'].strip())
    return captions


def split_images(images, held_out=1000, seed=0):
    """Split by image, because the captions of one image nearly repeat each other.

    The seed is fixed on its own, so that every training run is tested on the same images.
    """
    images = sorted(images)
    held_out = min(held_out, len(images) // 5)
    random.Random(seed).shuffle(images)
    return {
        'test': images[:held_out],
        'validation': images[held_out:2 * held_out],
        'train': images[2 * held_out:],
    }


def read_split(folder, images):
    """The official split of Flickr8k, from its three lists of file names. Images without captions are left out."""
    parts = {'train': 'train', 'validation': 'dev', 'test': 'test'}
    lists = {part: (Path(folder) / f'Flickr_8k.{name}Images.txt').read_text().split() for part, name in parts.items()}
    return {part: [image for image in names if image in images] for part, names in lists.items()}


# Custom Dataset
class ImageCaptionDataset(Dataset):
    """One item for each caption: the features of its image, and the caption as numbers."""

    def __init__(self, images, captions, features, vocab):
        self.features = features
        self.items = [(image, vocab.encode_caption(caption)) for image in images for caption in captions[image]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, caption = self.items[index]
        return self.features[image], torch.tensor(caption)


# Pad captions to same length
def collate_fn(batch):
    features, captions = zip(*batch, strict=True)
    return torch.stack(features), pad_sequence(captions, batch_first=True, padding_value=0)
