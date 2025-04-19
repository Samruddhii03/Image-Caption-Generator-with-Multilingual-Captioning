"""Tests for the app and the training code. The large models are replaced by small stand-ins."""
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase
from PIL import Image

from captions import views
from captions.models.multilingual_model import LANGUAGES, MultilingualTranslator, TranslationError, as_sentence
from captions.utils.media import frame_times, open_image
from training import evaluate, train
from training.cnn_model import CNNFeatureExtractor
from training.data_loader import read_captions, read_split, split_images


def picture(size=(80, 40), orientation=None):
    image, data = Image.new('RGB', size, 'red'), io.BytesIO()
    exif = image.getexif()
    if orientation:
        exif[0x0112] = orientation
    image.save(data, 'JPEG', exif=exif)
    return SimpleUploadedFile('photo.jpg', data.getvalue(), 'image/jpeg')


def video(seconds):
    from moviepy import VideoClip

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'clip.mp4'
        VideoClip(lambda t: np.zeros((64, 64, 3), 'uint8'), duration=seconds).write_videofile(path, fps=5, logger=None)
        return SimpleUploadedFile('clip.mp4', path.read_bytes(), 'video/mp4')


class AppTests(SimpleTestCase):
    def setUp(self):
        self.seen = []
        self.start(patch.object(views.caption_model, 'caption', self.caption))
        self.start(patch.object(views.translator, '_generate', lambda texts, code: [f'{code} {t}' for t in texts]))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.start(patch('tempfile.tempdir', self.temp.name))

    def start(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def caption(self, image):
        self.seen.append(image.size)
        return f'picture number {len(self.seen)}'

    def send(self, language='en', client=None, **files):
        return (client or self.client).post('/generate-caption/', {'language': language, **files})

    def test_first_upload_in_a_fresh_browser(self):
        browser = Client(enforce_csrf_checks=True)
        browser.get('/')
        token = browser.cookies['csrftoken'].value
        answer = browser.post('/generate-caption/', {'image': picture()}, headers={'X-CSRFToken': token})
        self.assertEqual(answer.status_code, 200)

    def test_page_offers_exactly_the_languages_that_can_be_translated(self):
        page = self.client.get('/').content.decode()
        self.assertEqual(page.count('<option'), len(LANGUAGES))
        self.assertIn('<option value="mr">Marathi</option>', page)

    def test_caption_is_translated(self):
        self.assertEqual(self.send('hi', image=picture()).json()['caption'], 'hi_IN Picture number 1.')

    def test_failed_translation_is_an_error_and_not_english(self):
        with patch.object(views.translator, '_generate', side_effect=OSError('no model')), self.assertLogs(level='ERROR'):
            answer = self.send('hi', image=picture())
        self.assertEqual((answer.status_code, answer.json()['status']), (500, 'error'))
        self.assertNotIn('no model', answer.json()['message'])

    def test_several_images_give_one_paragraph_in_order(self):
        answer = self.send(image=[picture(), picture(), picture()]).json()
        self.assertEqual(answer['caption'], 'Picture number 1. Picture number 2. Picture number 3.')

    def test_too_many_images(self):
        self.assertEqual(self.send(image=[picture() for _ in range(6)]).status_code, 400)
        self.assertEqual(self.seen, [])

    def test_too_large_upload(self):
        with self.settings(MAX_UPLOAD_MB=0):
            self.assertEqual(self.send(image=picture()).status_code, 400)

    def test_portrait_phone_photo_is_upright(self):
        self.send(image=picture((80, 40), orientation=6))
        self.assertEqual(self.seen, [(40, 80)])

    def test_files_of_the_wrong_type_are_refused(self):
        page = b'<script>alert(1)</script>'
        for kind in ('image', 'video'):
            answer = self.send(**{kind: SimpleUploadedFile('page.html', page, 'text/html')})
            self.assertEqual(answer.status_code, 400)
            self.assertIn('could not be read', answer.json()['message'])
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_video_lines_keep_their_times_and_nothing_is_left_on_disk(self):
        answer = self.send('fr', video=video(5)).json()
        self.assertEqual(answer['caption'].splitlines(), [
            '0s: fr_XX Picture number 1.', '2s: fr_XX Picture number 2.', '4s: fr_XX Picture number 3.'])
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_very_short_video_gets_one_caption(self):
        self.assertEqual(self.send(video=video(0.8)).json()['caption'], '0s: Picture number 1.')

    def test_long_video_is_limited(self):
        times = frame_times(120, max_frames=12)
        self.assertEqual((len(times), times[0], times[-1]), (12, 0, 110))


class TranslatorTests(SimpleTestCase):
    def translate(self, sentence, output, language='es'):
        translator = MultilingualTranslator()
        with patch.object(translator, '_generate', return_value=[output]):
            return translator.translate([sentence], language)

    def test_captions_become_sentences(self):
        self.assertEqual(as_sentence('two children are playing'), 'Two children are playing.')
        self.assertEqual(as_sentence('Is this a dog?'), 'Is this a dog?')

    def test_invented_text_is_refused(self):
        invented = 'En la misma sesión, la Comisión aprobó el proyecto de resolución sin someterlo a votación (véase párr.'
        with self.assertRaises(TranslationError):
            self.translate('Two children are playing with a ball.', invented)

    def test_marathi_consonants_are_joined(self):
        self.assertEqual(self.translate('A dog.', 'कुत \u094d रा', 'mr'), ['कुत\u094dरा'])


class TrainingTests(SimpleTestCase):
    def test_no_image_is_in_two_parts(self):
        images = [f'{i}.jpg' for i in range(100)]
        split = split_images(images)
        self.assertEqual(sorted(sum(split.values(), [])), sorted(images))
        self.assertEqual(split, split_images(reversed(images)))

    def test_official_split(self):
        with tempfile.TemporaryDirectory() as folder:
            for part, names in (('train', 'a.jpg\nb.jpg\n'), ('dev', 'c.jpg\n'), ('test', 'd.jpg\ngone.jpg\n')):
                (Path(folder) / f'Flickr_8k.{part}Images.txt').write_text(names)
            split = read_split(folder, ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg'])
        self.assertEqual(split, {'train': ['a.jpg', 'b.jpg'], 'validation': ['c.jpg'], 'test': ['d.jpg']})

    def test_features_are_computed_once_and_match_the_images(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new('RGB', (30, 60), 'blue').save(Path(folder) / 'a.png')
            Image.new('RGB', (60, 30), 'red').save(Path(folder) / 'b.png')
            torch.manual_seed(0)
            extractor = CNNFeatureExtractor(weights=None)
            cache = Path(folder) / 'features.pt'
            with patch('builtins.print'):
                first = train.load_features(folder, ['a.png', 'b.png'], cache, lambda: extractor)
            again = train.load_features(folder, ['a.png', 'b.png'], cache, lambda: self.fail('computed twice'))
            alone = extractor.extract_features([open_image(Path(folder) / 'b.png')])[0]
        self.assertEqual(first['a.png'].shape, (2048,))
        torch.testing.assert_close(again['b.png'], alone, rtol=1e-3, atol=1e-3)

    def test_model_learns_and_works_after_loading(self):
        texts = ['a red dog runs fast', 'two children play', 'a boat on the blue water', 'the man reads']
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder, patch('builtins.print'):
            file = Path(folder) / 'captions.txt'
            file.write_text('image,caption\n' + ''.join(f'{i}.jpg,{text} .\n' for i, text in enumerate(texts)))
            captions = read_captions(file)
            features = {image: torch.randn(2048) for image in captions}
            split = {'train': list(captions), 'validation': list(captions), 'test': []}
            checkpoint = train.train(captions, split, features, epochs=60, learning_rate=0.01, threshold=1,
                                     sizes={'embed_size': 32, 'hidden_size': 64, 'num_layers': 1})
            torch.save(checkpoint, Path(folder) / 'model.pt')
            model, vocab, loaded = train.load_checkpoint(Path(folder) / 'model.pt')
        self.assertLess(loaded['validation_loss'], loaded['history'][0]['validation_loss'] / 10)
        rows = model.generate(torch.stack(list(features.values())), vocab.word2idx['<SOS>'], vocab.word2idx['<EOS>'])
        self.assertEqual([vocab.decode_caption(row) for row in rows], texts)

    def test_scores_and_baseline(self):
        captions = {'a.jpg': ['A red dog runs on grass .'], 'b.jpg': ['Two boats on a lake .']}
        features = {'a.jpg': torch.tensor([1.0, 0.0]), 'b.jpg': torch.tensor([0.0, 1.0]), 'new.jpg': torch.tensor([0.2, 5.0])}
        copied = evaluate.nearest_captions(features, ['new.jpg'], ['a.jpg', 'b.jpg'], captions)
        self.assertEqual(copied, captions['b.jpg'])
        references = [['Two boats on a lake .', 'Boats float .']]
        self.assertEqual(evaluate.bleu(['two boats on a lake'], references)['bleu_4'], 1)
        self.assertLess(evaluate.bleu(['a red dog runs'], references)['bleu_4'], 0.01)
