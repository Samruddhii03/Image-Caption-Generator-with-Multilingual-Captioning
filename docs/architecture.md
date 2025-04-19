# Architecture

How one upload becomes a caption, and the reasons for the parts that are less obvious. The diagram is in the [README](../README.md#architecture).

## One request

A user uploads a 6-second video and chooses German.

1. `base.js` sends the file to `/generate-caption/` as `video`. Photos go as one or more `image` fields.
2. `views.py` checks the language and the size. `utils/media.py` writes the video to a temporary file, reads frames at 0, 2 and 4 seconds, and deletes the file, also after an error.
3. `CaptionModel` describes each frame in English.
4. `as_sentence` turns "a bar filled with bottles" into "A bar filled with bottles."
5. `MultilingualTranslator` translates the three sentences as a list, so that they stay separate.
6. `views.py` puts the times in front and sends the lines back. The page shows its own copy of the video, because the server has none.

## The parts

| File | Job |
|---|---|
| `captions/views.py` | One address for photos and video. Turns problems into messages for the user |
| `captions/utils/media.py` | The only place that opens uploads. Also used by the training |
| `captions/models/caption_model.py` | Loads BLIP or BLIP-2 and writes one caption |
| `captions/models/multilingual_model.py` | The language table, the translation, and the check for invented text |
| `training/` | The CNN+LSTM. The app does not import it |
| `experiments/full_stop.py` | Translates the same captions in three styles and counts the failures |

## Reasons

**Models load on first use.** Django imports the views for every command. When the model was loaded there, even `manage.py check` had to load it. A lock makes sure that two first requests do not load it twice.

**The language table is the only list of languages.** The menu on the page is built from it. A language in the menu therefore always has a code that mBART knows.

**The length check is a rule of thumb.** A translation counts as invented when it has more than 2.2 times the characters of its caption, plus 10. In the experiment, this found 12 Spanish captions, and a search for typical words of a report found no others. It would miss an invented sentence of ordinary length.

**Uploads are judged by their content.** A file is accepted when Pillow or MoviePy can read it. The name and the type sent by the browser are not used.

## What would have to change for many users

The models run inside the web process, so requests compete for the same processor. For more than a few users, captioning would move to a separate worker with a queue, and the page would ask for the result later.
