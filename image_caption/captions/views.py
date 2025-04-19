import logging

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render

from .models.caption_model import CaptionModel
from .models.multilingual_model import LANGUAGES, MultilingualTranslator, as_sentence
from .utils.media import UploadError, extract_frames, open_image

logger = logging.getLogger(__name__)

# Neither loads anything yet. The models load on the first caption and the first translation
caption_model = CaptionModel(settings.CAPTION_MODEL)
translator = MultilingualTranslator()


# Home page view
def index(request):
    return render(request, 'captions/index.html', {
        'languages': [(code, name) for code, (name, _) in LANGUAGES.items()],
        'max_images': settings.MAX_IMAGES,
        'max_upload_mb': settings.MAX_UPLOAD_MB,
    })


def check_size(files):
    if sum(file.size for file in files) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The upload is too large. The limit is {settings.MAX_UPLOAD_MB} MB.")


# One caption per image, joined into one paragraph
def caption_images(files, language):
    if len(files) > settings.MAX_IMAGES:
        raise UploadError(f"Please choose at most {settings.MAX_IMAGES} images.")
    check_size(files)
    images = [open_image(file) for file in files]
    captions = [as_sentence(caption_model.caption(image)) for image in images]
    separator = '' if language == 'ja' else ' '
    return {'caption': separator.join(translator.translate(captions, language))}


# One line per frame. The times are added after the translation, so that they stay correct
def caption_video(file, language):
    check_size([file])
    duration, frames = extract_frames(file, settings.MAX_VIDEO_FRAMES)
    captions = [as_sentence(caption_model.caption(image)) for _, image in frames]
    captions = translator.translate(captions, language)
    lines = [f"{time:.0f}s: {caption}" for (time, _), caption in zip(frames, captions, strict=True)]
    return {'caption': "\n".join(lines), 'note': f"{len(frames)} frame(s) from a {duration:.0f} s video"}


# Unified handler
def generate_caption_view(request):
    images = request.FILES.getlist('image')
    video = request.FILES.get('video')
    language = request.POST.get('language', 'en')
    if request.method != 'POST' or not (images or video) or language not in LANGUAGES:
        return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

    try:
        result = caption_images(images, language) if images else caption_video(video, language)
        return JsonResponse({'status': 'success', **result})
    except UploadError as error:
        return JsonResponse({'status': 'error', 'message': str(error)}, status=400)
    except Exception:
        logger.exception("Captioning failed")
        message = 'The caption could not be created. The server log has the details.'
        return JsonResponse({'status': 'error', 'message': message}, status=500)
