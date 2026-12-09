'''
The preprocessing should start with simple h&e images that has a corresponding mIF pdf image.
This is so we can get a start to the pipeline. 
We can then at a later implement preprocessing for other types of data
(e.g. ome.zarr)
'''

'''
First we need to crop a single slize of the h&e image. Lets convert the entire image into smaller tiles
Then in the beginning use the center tile for testing (center tile is not background)

'''


from pahtlib import Path
import numpy as np
from PIL import Image as PILImage


class PreProcessing:
    def __init__(self):
        pass



class HESlide:
    def __init__(self, path, mpp=None):
        self.path = path
        self.mpp = mpp



