"""Reference renders of the organic SDF hand (turntable + fingertip close-up)."""
import sys
import numpy as np
from PIL import Image
import hand3d as H
import shots_macro as SM
from common import to_u8

out = sys.argv[1]
pose = H.Pose(); pose.pos = np.array([0, SM.REST_Y, 0.0]); pose.splinter = 'none'
sc = H.HandScene(pose, SM.TABLE_SPL)
views = {'top': ((0, 260, 40), (0, 0, 50), 50), 'front_left': ((-150, 95, 230), (-5, 5, 50), 50),
         'thumb_side': ((-230, 70, 40), (0, 8, 50), 50), 'pinky_side': ((230, 80, 70), (0, 8, 50), 50),
         'fingertip_macro': ((-60, 35, 175), (-33, 6, 128), 26)}
ims = []
for name, (p, t, fov) in views.items():
    img, _, _ = H.render(H.Cam(p, t, fov), sc, 360, 640, 0)
    im = Image.fromarray(to_u8(img)).resize((720, 1280), Image.NEAREST)
    im.save(f"{out}/hand_{name}.png")
    ims.append(im.resize((360, 640), Image.NEAREST))
sheet = Image.new('RGB', (360 * len(ims), 640))
for i, im in enumerate(ims):
    sheet.paste(im, (i * 360, 0))
sheet.save(f"{out}/hand_reference_sheet.png")
