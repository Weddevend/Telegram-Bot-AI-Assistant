import json
import os

import numpy as np
import pytest
from PIL import Image

from fileai import background as bg
from fileai.storage import ToolError, Workspace
from fileai.tools import build_tools


def test_smudges_are_removed_and_second_object_stays():
    alpha = np.zeros((200, 300), np.float32)
    alpha[50:150, 50:120] = 1     # main object
    alpha[60:100, 200:230] = .95  # second object
    alpha[10:40, 150:290] = .3    # smudge
    clean = bg.keep_subject(alpha)
    assert clean[100, 80] == 1 and clean[80, 215] == 1 and clean[20, 200] == 0


def test_empty_photo_has_no_subject():
    with pytest.raises(bg.NoSubject):
        bg.keep_subject(np.full((100, 100), .3, np.float32))


def test_faint_cloud_with_a_bright_spot_is_not_a_subject():
    alpha = np.full((200, 200), .3, np.float32)
    alpha[90:110, 90:110] = 1
    with pytest.raises(bg.NoSubject):
        bg.keep_subject(alpha)


def test_close_up_cannot_lose_a_part_seen_before():
    calls = []

    def predict(picture):
        mask = np.zeros((picture.height, picture.width), np.float32)
        calls.append(picture.size)
        if len(calls) == 1:
            mask[100:300, 150:250] = 1
            mask[150:180, 250:300] = 1  # an arm
        else:
            mask[24:224, 24:124] = 1
        return mask

    alpha = bg.subject_mask(Image.new('RGB', (800, 600)), predict)
    assert len(calls) == 2 and alpha[165, 285] > .9 and alpha[400, 600] == 0


def test_edge_colour_is_cleaned_and_solid_pixels_are_exact():
    alpha = np.zeros((60, 60), np.float32)
    alpha[:, 30:] = 1
    alpha[:, 28:30] = .5
    subject, old = np.array([200, 40, 40]), np.array([0, 0, 255])
    photo = (subject * alpha[..., None] + old * (1 - alpha[..., None])).astype(np.uint8)
    result = np.asarray(bg.clean_colors(Image.fromarray(photo), alpha)).astype(int)
    assert result[30, 29, 2] < photo[30, 29, 2] - 60  # less blue in the half-transparent edge
    assert tuple(result[30, 45]) == (200, 40, 40, 255)


@pytest.fixture
def cut(tmp_path, monkeypatch):
    import fileai.tools as tools
    ws = Workspace(tmp_path / 'files')
    source = ws.allocate('.png')
    Image.new('RGB', (40, 30), 'green').save(source)
    ws.store(source, 'cat.png')
    jobs = []

    def prepare(model, fail=()):
        monkeypatch.setattr(bg, 'choose_model', lambda: model)

        def worker(operation, source, target, timeout):
            jobs.append(operation)
            if operation in fail:
                raise ToolError(fail[operation])
            Image.new('RGBA', (40, 30), (0, 0, 0, 0)).save(target)
        monkeypatch.setattr(tools, 'run_worker', worker)
        tool = {t.name: t for t in build_tools(ws, None)}['remove_background']
        return ws, lambda **args: json.loads(tool.invoke({'file_id': 'cat.png', **args}))
    return prepare, jobs


def test_light_model_replaces_best_when_memory_runs_out(cut):
    prepare, jobs = cut
    _, call = prepare(bg.BEST, {'background-best': 'Processing failed'})
    assert call()['result']['name'] == 'cat_no_background.png'
    assert jobs == ['background-best', 'background-light']


def test_no_subject_is_reported_without_a_second_try(cut):
    prepare, jobs = cut
    _, call = prepare(bg.BEST, {'background-best': 'No clear person or object was found in this photo.'})
    assert 'No clear' in call()['error'] and len(jobs) == 1


def test_plain_colour_background(cut):
    prepare, _ = cut
    ws, call = prepare(bg.LIGHT)
    with Image.open(ws.get(call(color='white')['result']['file_id'])) as image:
        assert image.mode == 'RGB' and image.getpixel((5, 5)) == (255, 255, 255)
    assert 'colour' in call(color='very nice')['error']


@pytest.mark.skipif(not os.getenv('FILEAI_TEST_REMBG'), reason='Downloads a 180 MB model')
def test_real_light_model(tmp_path):
    from fileai.storage import run_worker
    photo = Image.open(os.environ['FILEAI_TEST_REMBG'])
    source, target = tmp_path / 'in.png', tmp_path / 'out.png'
    photo.save(source)
    run_worker('background-light', source, target, 600)
    alpha = np.asarray(Image.open(target))[:, :, 3]
    assert .02 < (alpha > 200).mean() < .95 and (alpha == 0).mean() > .05
    Image.new('RGB', (300, 300), 'gray').save(source)
    with pytest.raises(ToolError, match='No clear'):
        run_worker('background-light', source, target, 600)
