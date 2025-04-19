"""Train the CNN+LSTM on Flickr8k. Run from the folder with manage.py:

    python -m training.train --images data/Images --captions data/captions.txt
"""
import argparse
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from captions.utils.media import open_image
from training.caption_generator import CaptionGenerator
from training.cnn_model import CNNFeatureExtractor
from training.data_loader import (
    ImageCaptionDataset,
    Vocabulary,
    collate_fn,
    read_captions,
    read_split,
    split_images,
)


def load_features(image_dir, images, cache_file, make_extractor, batch_size=64):
    """Features for each image. The CNN is not trained, so they are computed once and saved."""
    cache_file = Path(cache_file)
    features = torch.load(cache_file) if cache_file.exists() else {}
    missing = [image for image in images if image not in features]
    if missing:
        extractor = make_extractor()
        for start in range(0, len(missing), batch_size):
            names = missing[start:start + batch_size]
            rows = extractor.extract_features([open_image(Path(image_dir) / name) for name in names])
            # clone, or each row would be saved together with its whole batch
            features.update({name: row.clone() for name, row in zip(names, rows, strict=True)})
            print(f'Features: {start + len(names)}/{len(missing)}', flush=True)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, cache_file)
    return features


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    """One pass over the data. Returns the mean loss per word. Without an optimizer, nothing is learned."""
    model.train(optimizer is not None)
    total, words = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for features, captions in dataloader:
            features, captions = features.to(device), captions.to(device)
            outputs = model(features, captions[:, :-1])
            targets = captions[:, 1:]
            loss = criterion(outputs.flatten(0, 1), targets.flatten())
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            count = (targets != 0).sum().item()
            total, words = total + loss.item() * count, words + count
    return total / words


def train(captions, split, features, sizes, epochs=20, batch_size=32, learning_rate=0.001, threshold=5, seed=0,
          device='cpu'):
    """Train and return a checkpoint of the epoch with the lowest validation loss."""
    torch.manual_seed(seed)
    vocab = Vocabulary(threshold)
    vocab.build_vocab(caption for image in split['train'] for caption in captions[image])  # Training captions only
    loaders = {
        part: DataLoader(ImageCaptionDataset(split[part], captions, features, vocab), batch_size=batch_size,
                         shuffle=part == 'train', collate_fn=collate_fn)
        for part in ('train', 'validation')
    }
    sizes = {'vocab_size': len(vocab), **sizes}
    model = CaptionGenerator(**sizes).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best, history = None, []
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, loaders['train'], criterion, device, optimizer)
        validation_loss = run_epoch(model, loaders['validation'], criterion, device)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'validation_loss': validation_loss})
        print(f'Epoch [{epoch}/{epochs}], Loss: {train_loss:.3f}, Validation loss: {validation_loss:.3f}', flush=True)
        if best is None or validation_loss < best['validation_loss']:
            best = {'epoch': epoch, 'validation_loss': validation_loss, 'model': copy.deepcopy(model.state_dict())}
    return {**best, 'sizes': sizes, 'words': list(vocab.word2idx), 'split': split, 'seed': seed, 'history': history}


def load_checkpoint(path, device='cpu'):
    """Return the trained model, its vocabulary and the whole checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    vocab = Vocabulary()
    vocab.add_words(checkpoint['words'])
    model = CaptionGenerator(**checkpoint['sizes']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), vocab, checkpoint


def main():
    parser = argparse.ArgumentParser(description='Train the CNN+LSTM captioning model')
    parser.add_argument('--images', required=True, help='folder with the images')
    parser.add_argument('--captions', required=True, help='CSV file with the columns image and caption')
    parser.add_argument('--split', help='folder with the official lists such as Flickr_8k.trainImages.txt. '
                                        'Without it, the images are split at random')
    parser.add_argument('--features', default='checkpoints/features.pt', help='where the image features are kept')
    parser.add_argument('--output', default='checkpoints/caption_generator.pt')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    captions = read_captions(args.captions)
    features = load_features(args.images, sorted(captions), args.features, lambda: CNNFeatureExtractor(device=device))
    split = read_split(args.split, captions) if args.split else split_images(captions)
    checkpoint = train(captions, split, features,
                       sizes={'embed_size': 256, 'hidden_size': 512, 'num_layers': 1}, epochs=args.epochs,
                       batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed, device=device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f"Saved epoch {checkpoint['epoch']} to {args.output}")


if __name__ == '__main__':
    main()
