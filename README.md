<div align="center">

# Image Caption Generator with Multilingual Captioning

**Upload photos or a short video, and get a caption in one of nine languages. Everything runs on your own computer.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Django](https://img.shields.io/badge/Django-5.2-092E20)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

[Quick start](#quick-start) · [Features](#features) · [The missing full stop](#the-missing-full-stop) · [Results](#results) · [Architecture](#architecture) · [Limitations](#limitations)

</div>

---

## Overview

Most captioning models write English only. This project puts a translation step behind one, so the same photo can be described in Hindi, Marathi, Japanese or six other languages. BLIP writes the caption, mBART-50 translates it, and a Django page connects the two. Several photos become one paragraph, and a video gets a line for each moment.

The repository also has the CNN+LSTM side of the project: a ResNet50 and an LSTM trained on Flickr8k, scored on the same photos as BLIP. The project was published in two papers, in [November 2024](https://ijirt.org/Article?manuscript=169564) and [June 2025](https://ijirt.org/Article?manuscript=180726).

![Three photos and one Hindi paragraph](docs/images/app.png)

*A real run with three photos in Hindi. It also shows the translation quality fairly: BLIP wrote "a close up of a cat", and mBART turned the close-up into नक्शा, a map.*

> [!NOTE]
> The first caption downloads BLIP (1 GB), and the first translation downloads mBART-50 (2.4 GB). After that, the models are read from disk.

## Features

| Feature | What it does | Notes |
|---|---|---|
| Photo captions | One sentence for each photo | Photos taken on a phone are turned upright first |
| Several photos | One paragraph, in the order of the files | Up to 5. The sentences are joined, not connected into a story |
| Video captions | One line for each moment, with its time | A frame every 2 seconds, at most 12, spread over the video |
| Nine languages | English, Hindi, Marathi, Spanish, French, German, Italian, Japanese, Russian | Translated from the English caption |
| Uploads are not kept | Photos stay in memory, and videos are deleted after reading | The size limit is 100 MB and can be changed |
| Training | Trains and scores the CNN+LSTM on Flickr8k | A graphics card is recommended |

## The missing full stop

The first version of the translation step turned this caption

> dogs chase each other

into Spanish that begins like this:

> El Comité recomienda al Estado Parte que adopte todas las medidas necesarias para garantizar la igualdad de oportunidades …

That is a committee recommending equal opportunities to a state. mBART had not translated the caption at all. It had made up a sentence that reads like a United Nations report, and nothing in the program noticed.

The only thing wrong with the caption was its style. Captioning models write in lower case and leave out the full stop. The same 100 Flickr8k captions, translated in three styles:

| Spanish, 100 captions | Invented translations |
|---|---|
| As a captioning model writes them | 12 |
| With a full stop | 0 |
| With a capital letter and a full stop | 0 |

Short captions are hit hardest: 9 of the 23 with up to seven words, against 3 of the 77 longer ones. BLIP's captions have six words on average.

Only Spanish was affected. In Hindi, Marathi, French, German, Italian, Japanese and Russian, the same 100 captions gave no invented text in any of the three styles, so testing one of those languages would have shown nothing.

So the app writes every caption as a proper sentence before it translates. It also refuses a translation that is far longer than its caption, and shows an error instead of the wrong text. Repeat the experiment with `python -m experiments.full_stop`. The counts are in [`results/full_stop.json`](results/full_stop.json).

## Results

### Measured with this code

All systems describe the 1,000 photos of the official Flickr8k test split. None of them were used to train the CNN+LSTM.

| System | BLEU-1 | BLEU-4 | METEOR |
|---|---|---|---|
| Baseline: copy the caption of the most similar training photo | 0.436 | 0.084 | 0.296 |
| CNN+LSTM, mean of three training runs | 0.525 | 0.132 | 0.335 |
| BLIP base, as downloaded | 0.613 | 0.251 | 0.389 |

Source: [`results/captioning_scores.json`](results/captioning_scores.json). The CNN+LSTM beats the baseline by 0.040 METEOR (95% interval 0.028 to 0.051), and BLIP beats the CNN+LSTM by 0.053 (0.040 to 0.067). BLEU-1 of the three runs goes from 0.505 to 0.547.

The CNN+LSTM learned the common scenes of Flickr8k and falls back on them. It wrote about 350 different captions for 1,000 photos. For a girl holding a cake with candles, one run wrote "a man in a blue shirt is standing on a street with a man in a black jacket". All three runs were at their best after 4 of 20 epochs, and then started to memorise.

BLIP is probably further ahead than BLEU shows, because BLEU lowers the score of short captions, and BLIP writes six words where people write eleven. Flickr photos may also have been part of its own training data.

### Reported in the paper

The [June 2025 paper](https://ijirt.org/Article?manuscript=180726) describes an earlier model: InceptionV3 and an LSTM, built with TensorFlow/Keras and trained on a part of Flickr8k for 20 epochs.

| Measure | Reported value |
|---|---|
| BLEU, average | about 0.62 |
| METEOR, average | about 0.54 |
| Fluency, rated by 10 people | 4.3 of 5 |
| Relevance, rated by 10 people | 4.6 of 5 |

That model is not in this repository. The code here uses ResNet50 and PyTorch, so the two tables come from different models and test setups and cannot be compared directly.

## Architecture

```mermaid
flowchart LR
    U["Photos or a video<br/>browser"] --> M["Check, turn upright, pick frames<br/>captions/utils/media.py"]
    M --> C["BLIP writes an English caption<br/>captions/models/caption_model.py"]
    C --> S["Capital letter and full stop<br/>captions/models/multilingual_model.py"]
    S --> T["mBART-50 translates<br/>captions/models/multilingual_model.py"]
    T --> A["Paragraph, or lines with times<br/>captions/views.py"]
    M -. "not an image or video" .-> E["Error message"]
    T -. "far too long" .-> E
    classDef model fill:#dbeafe,stroke:#2563eb,color:#111
    class C,T model
```

The blue steps are the pretrained models. They load when they are first needed and then stay in memory. The times of a video never pass through a model: they are added after the translation, so they cannot get mixed up.

### Design decisions

| Decision | Why it fits here | What it costs |
|---|---|---|
| Caption in English, then translate | Any captioning model can be used, and a new language is one line in a table | Mistakes add up: a wrong caption is translated faithfully |
| One mBART-50 model for all languages | One download and one code path. No language can be offered that has no model | 2.4 GB, even for someone who needs only Hindi |
| BLIP base by default, BLIP-2 as a setting | Runs on a laptop without a graphics card. BLIP-2 is a 15 GB download | Short, plain captions |
| Show an error when a translation fails | Falling back to English would look like a success | The user has to try again |
| Split Flickr8k by photo, with the official lists | Each photo has five similar captions, which must not end up on both sides | None |

More in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Web app | Django 5.2.20, Bootstrap 5.3.9 | The page and the upload |
| Images and video | Pillow 11.3.0, MoviePy 2.2.1 | Reading photos, picking frames |
| Captioning | BLIP base, Transformers 5.27.1 | English captions |
| Translation | mBART-50 many-to-many | Eight languages |
| Training | PyTorch 2.16.0, torchvision 0.29.2 | ResNet50 features and the LSTM |
| Scoring | NLTK 3.10.4 | BLEU and METEOR |

## Quick start

### Prerequisites

| Need | Details |
|---|---|
| Python | 3.11 |
| Disk space | About 3.5 GB for the models, plus the Python packages |
| Memory | mBART-50 alone needed 4.2 GB at its peak. Tested on a laptop with 16 GB |
| Graphics card | Not needed for the app |

### Run locally

1. Clone the repository.
   ```bash
   git clone https://github.com/Samruddhii03/Image-Caption-Generator-with-Multilingual-Captioning.git
   cd Image-Caption-Generator-with-Multilingual-Captioning
   ```
2. Create a virtual environment and install the dependencies.
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Start the app.
   ```bash
   cd image_caption
   python manage.py runserver
   ```

Open http://127.0.0.1:8000, choose a photo and a language, and click **Generate Caption**. The first caption waits for the download, about 3.5 minutes in our test. After that, a photo took about 1.3 seconds in English on a laptop processor (Intel i7-1260P).

## Usage

Real answers from a run on that laptop:

| Upload | Language | Answer | Time |
|---|---|---|---|
| A shelf of bottles | English | A bar filled with bottles of alcohol. | 1.3 s |
| A football and small balls | Hindi | जमीन पर एक फुटबाल गेंद। | 5.6 s, including loading mBART |
| A football, a house, a man | English | A soccer ball on the ground. A house with a driveway in front of it. A man with a beard standing in front of trees. | 3.9 s |

### Train the CNN+LSTM

Get [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) and the [official split lists](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip), and put them into `image_caption/data/`. Then, in the folder `image_caption`:

```bash
python -m training.train --images data/Images --captions data/captions.txt --split data --output checkpoints/seed0.pt
python -m training.evaluate --images data/Images --captions data/captions.txt --checkpoints checkpoints/seed0.pt
```

Details about the model and the data are in the [model card](docs/model-card.md).

## Configuration

Every setting is optional. To change one, copy `.env.example` to `.env` in the main folder.

| Variable | Description | Default |
|---|---|---|
| `DJANGO_SECRET_KEY` | Needed as soon as other people can reach the app | a new one at each start |
| `DJANGO_DEBUG` | Shows error details in the browser | `true` |
| `DJANGO_ALLOWED_HOSTS` | Addresses of the app, separated by commas | none |
| `CAPTION_MODEL` | A BLIP or BLIP-2 model from Hugging Face | `Salesforce/blip-image-captioning-base` |
| `MAX_UPLOAD_MB` | Size limit for one upload | `100` |

## Project structure

```text
image_caption/
├── manage.py
├── image_caption/          # Django settings and addresses
├── captions/               # The web app
│   ├── views.py            # From the upload to the answer
│   ├── models/             # BLIP and mBART-50
│   ├── utils/media.py      # Reads images and videos
│   ├── templates/, static/ # The page
│   └── tests.py
├── training/               # The CNN+LSTM: data, model, training, scoring
└── experiments/            # The full stop experiment
results/                    # Measured scores
docs/                       # Architecture and model card
```

## Development

| Task | Command, in `image_caption/` |
|---|---|
| Run the tests | `python manage.py test` |

The 20 tests replace the large models with small stand-ins, so they need no download and finish in seconds. They cover uploads, languages, video times, wrong files, and a small training run that has to learn four captions by heart.

<details>
<summary>Troubleshooting</summary>

| Problem | Fix |
|---|---|
| "You have 18 unapplied migration(s)" at the start | Harmless. The app does not use the database |
| The BLIP download does not move | Download the files from its Hugging Face page into a folder, and put the path of the folder into `CAPTION_MODEL` |
| "The caption could not be created" | The terminal shows the reason |

</details>

## Limitations

- **Translations contain mistakes.** In the tests, Hindi turned an umbrella into a roof, one Russian sentence kept the English word "parked", and one Marathi word came out half in Latin letters. The length check finds invented text, not small errors. No speaker of these languages has rated them yet.
- **Captions are short and sometimes wrong.** BLIP described a dog fetching a stick from a lake as "the water is brown".
- **Several photos are described one by one.** The paragraph does not say how they are connected.
- **Long videos are sampled.** With 12 frames, a scene that is shorter than a twelfth of the video can be missed.
- **BLIP-2 was not tested** with this version, because it did not fit the test computer.
- **Made for one computer.** One slow caption keeps the server busy, and there is no login.

## Documentation

| Document | Purpose |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | How a request moves through the code, and why it is built this way |
| [`docs/model-card.md`](docs/model-card.md) | The CNN+LSTM: data, training, scores, and where it fails |

## Licence and credits

The code is under the [MIT licence](LICENSE). The models and the dataset have their own terms: [BLIP base](https://huggingface.co/Salesforce/blip-image-captioning-base) (BSD-3-Clause), [mBART-50](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt) (MIT, from fairseq), and Flickr8k, which is not included here. The photos in the screenshot come from the scikit-image samples: coffee by Rachel Michetti and cat by Stefan van der Walt (both CC0), rocket by SpaceX (public domain).

Built by [Samruddhi Patil](https://github.com/Samruddhii03). The papers were written with Swarda Jangam and Prof. Tejaswini Mali (2024), and with Swarda Jangam and Nikita Khawase (2025).
