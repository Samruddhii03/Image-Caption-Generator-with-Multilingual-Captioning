"""Score captions on the Flickr8k images that no model was trained on. Run from the folder with manage.py:

    python -m training.evaluate --images data/Images --captions data/captions.txt --checkpoints checkpoints/seed0.pt
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from nltk.translate.bleu_score import corpus_bleu

from captions.models.caption_model import CaptionModel
from captions.utils.media import open_image
from training.data_loader import read_captions, tokenize
from training.train import load_checkpoint

BLEU_WEIGHTS = [(1,), (1 / 2, 1 / 2), (1 / 3, 1 / 3, 1 / 3), (1 / 4, 1 / 4, 1 / 4, 1 / 4)]


def model_captions(model, vocab, features, images, batch_size=256):
    """Captions of the CNN+LSTM for these images."""
    result = []
    device = next(model.parameters()).device
    for start in range(0, len(images), batch_size):
        batch = torch.stack([features[image] for image in images[start:start + batch_size]]).to(device)
        rows = model.generate(batch, vocab.word2idx['<SOS>'], vocab.word2idx['<EOS>'])
        result += [vocab.decode_caption(row) for row in rows]
    return result


def nearest_captions(features, images, train_images, captions):
    """The baseline: copy the first caption of the training image with the most similar features."""
    known = torch.nn.functional.normalize(torch.stack([features[image] for image in train_images]), dim=1)
    wanted = torch.nn.functional.normalize(torch.stack([features[image] for image in images]), dim=1)
    return [captions[train_images[i]][0] for i in (wanted @ known.T).argmax(1).tolist()]


def bleu(predictions, references):
    """BLEU-1 to BLEU-4. `references` has all human captions for each prediction."""
    scores = corpus_bleu([[tokenize(r) for r in group] for group in references], [tokenize(p) for p in predictions],
                         weights=BLEU_WEIGHTS)
    return {f'bleu_{n}': score for n, score in enumerate(scores, 1)}


def meteor(predictions, references):
    """One METEOR score for each image."""
    import nltk
    from nltk.translate.meteor_score import meteor_score

    nltk.download('wordnet', quiet=True)
    return [meteor_score([tokenize(r) for r in group], tokenize(p))
            for p, group in zip(predictions, references, strict=True)]


def main():
    parser = argparse.ArgumentParser(description='Score the captioning models on held-out images')
    parser.add_argument('--images', required=True)
    parser.add_argument('--captions', required=True)
    parser.add_argument('--checkpoints', nargs='+', required=True, help='one or more files written by training.train')
    parser.add_argument('--features', default='checkpoints/features.pt')
    parser.add_argument('--pretrained', default='Salesforce/blip-image-captioning-base')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    captions = read_captions(args.captions)
    features = torch.load(args.features)
    loaded = [load_checkpoint(path, device) for path in args.checkpoints]
    split = loaded[0][2]['split']
    if any(checkpoint['split'] != split for _, _, checkpoint in loaded):
        raise SystemExit('The checkpoints were trained on different splits, so they cannot be compared.')
    images = split['test']

    systems = {'nearest_image': nearest_captions(features, images, split['train'], captions)}
    for model, vocab, checkpoint in loaded:
        systems[f"cnn_lstm_seed{checkpoint['seed']}"] = model_captions(model, vocab, features, images)
    pretrained, systems['blip'] = CaptionModel(args.pretrained), []
    for number, image in enumerate(images, 1):
        systems['blip'].append(pretrained.caption(open_image(Path(args.images) / image)))
        if number % 100 == 0:
            print(f'BLIP: {number}/{len(images)}', flush=True)

    references = [captions[image] for image in images]
    per_image = {name: meteor(texts, references) for name, texts in systems.items()}
    scores = {name: {**bleu(texts, references), 'meteor': statistics.mean(per_image[name])}
              for name, texts in systems.items()}
    report = {
        'images': {part: len(names) for part, names in split.items()},
        'pretrained': args.pretrained,
        'device': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
        'scores': scores,
        'training': {f"seed{c['seed']}": {'best_epoch': c['epoch'], 'words': len(c['words']), 'history': c['history']}
                     for _, _, c in loaded},
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'scores.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for file, table in (('captions.csv', systems), ('meteor_per_image.csv', per_image)):
        with open(output / file, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['image', *table])
            writer.writerows(zip(images, *table.values(), strict=True))
    for name, values in scores.items():
        print(f'{name:16}', '  '.join(f'{key} {value:.3f}' for key, value in values.items()))


if __name__ == '__main__':
    main()
