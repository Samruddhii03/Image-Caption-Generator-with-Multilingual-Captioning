"""Does mBART invent text when a caption has no full stop? Run from the folder with manage.py:

    python -m experiments.full_stop --captions data/captions.txt --split data
"""
import argparse
import csv
import json
from pathlib import Path

from captions.models.multilingual_model import LANGUAGES, MultilingualTranslator, as_sentence, looks_invented
from training.data_loader import read_captions, read_split

STYLES = {
    'as written by a captioning model': lambda text: text,
    'full stop only': lambda text: text + '.',
    'capital letter and full stop': as_sentence,
}


def main():
    parser = argparse.ArgumentParser(description='Translate the same captions in three styles')
    parser.add_argument('--captions', required=True)
    parser.add_argument('--split', required=True, help='folder with the official Flickr8k lists')
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--languages', nargs='+', default=[code for code in LANGUAGES if code != 'en'])
    parser.add_argument('--output', default='results')
    args = parser.parse_args()

    captions = read_captions(args.captions)
    images = read_split(args.split, captions)['test'][:args.count]
    # The style of a captioning model: lower case, without a full stop
    texts = [captions[image][0].lower().rstrip(' .') for image in images]
    translator = MultilingualTranslator()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(output / 'full_stop.csv', 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['language', 'style', 'caption', 'translation', 'too_long'])
        for language in args.languages:
            for style, write in STYLES.items():
                sources, translations = [write(text) for text in texts], []
                for start in range(0, len(sources), 20):
                    translations += translator._generate(sources[start:start + 20], LANGUAGES[language][1])
                flags = [looks_invented(s, t) for s, t in zip(sources, translations, strict=True)]
                writer.writerows((language, style, *row) for row in zip(texts, translations, flags, strict=True))
                counts.setdefault(language, {})[style] = sum(flags)
                print(language, '|', style, '|', sum(flags), 'of', len(flags), 'far too long', flush=True)
                file.flush()
    report = {'captions': len(texts), 'model': translator.name, 'far_too_long': counts}
    (output / 'full_stop.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
