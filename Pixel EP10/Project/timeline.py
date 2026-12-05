"""Master timeline - the original narration is the timing reference.

VO[i] = (file, start time in the episode). Durations are measured from the
original files; nothing is time-stretched or re-recorded.
"""
VO = [
    ('VOICE 01.mp3', 0.25),   # The Hidden Beginning
    ('VOICE 02.mp3', 10.00),  # The Factory of Life
    ('VOICE 03.mp3', 21.60),  # The Transformation
    ('VOICE 04.mp3', 33.15),  # Building a Swimmer
    ('VOICE 05.mp3', 44.55),  # Meet Our Heroes
    ('VOICE 06.mp3', 58.50),  # A New Beginning
    ('VOICE 07.mp3', 70.40),  # The Next Adventure
]
TITLES = ['The Hidden Beginning', 'The Factory of Life', 'The Transformation', 'Building a Swimmer',
          'Meet Our Heroes', 'A New Beginning', 'The Next Adventure']
DURATION = 84.6
FPS = 30
T = {f'v{i + 1}': s for i, (f, s) in enumerate(VO)}
