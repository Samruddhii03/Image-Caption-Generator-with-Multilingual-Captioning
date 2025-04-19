# Model card: CNN+LSTM for Flickr8k

A small captioning model, trained from scratch on 6,000 photos. It shows how far this classic design gets, and it is not used by the web app. The trained files are not in the repository.

## Model

| Part | Details |
|---|---|
| Image | ResNet50 with ImageNet weights (`IMAGENET1K_V1`), not trained further, 2,048 numbers per photo |
| Text | One LSTM layer, 512 units, word vectors of 256 numbers |
| Start | The photo goes through one linear layer and is the first input of the LSTM |
| Vocabulary | 2,538 entries: words that appear at least 5 times in the training captions, and four special ones |
| Writing | The most likely next word each time, at most 20 words |

## Data

| | |
|---|---|
| Source | Flickr8k: about 8,000 photos from Flickr with five English captions each |
| Split | Official lists: 6,000 for training, 1,000 for validation, 1,000 for testing |
| Preparation | Photos resized to 224 x 224. Captions in lower case, without punctuation |
| Terms | Not included in this repository. Check the terms of the dataset before using it |

The split is by photo. The vocabulary comes from the training captions only.

## Training

Adam, learning rate 0.001, 32 captions per step, 20 epochs, seeds 0, 1 and 2, on a Tesla T4 at Kaggle. The epoch with the lowest validation loss is kept, which was epoch 4 in all three runs.

## Scores

1,000 test photos, from [`results/captioning_scores.json`](../results/captioning_scores.json):

| Run | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR |
|---|---|---|---|---|---|
| Seed 0 | 0.505 | 0.317 | 0.198 | 0.128 | 0.334 |
| Seed 1 | 0.522 | 0.335 | 0.205 | 0.128 | 0.335 |
| Seed 2 | 0.547 | 0.356 | 0.223 | 0.142 | 0.337 |

No setting was tuned, and the test photos were scored once. The scores come from NLTK, on lower-case text without punctuation. Other tools prepare the text differently, so small differences from published scores mean little.

## Where it fails

- **It repeats itself.** 342 to 380 different captions for 1,000 photos. The most frequent one of seed 1 appears 41 times.
- **It guesses the usual scene.** Dogs jump and run in the snow, and people wear blue shirts, also when the photo shows something else.
- **Rare words are missing.** 37, 218 and 138 captions of the three runs contain `<UNK>`, the placeholder for an unknown word.
- **It inherits its data.** Flickr8k shows mostly people and dogs outdoors. Photos of other things get captions about people and dogs.
