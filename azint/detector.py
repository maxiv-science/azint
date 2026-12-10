import inspect
try:
    import h5py
except ImportError:
    h5py = None
import numpy as np

'''
The detector system has to be compatible with pyFAI since
we read the detectors from the pyFAI generated poni Files
So all the detector class names have to match their pyFAI
equivalent
'''

class Detector():
    def __init__(self, pixel1, pixel2, max_shape, pixel_corners=None):
        self.pixel1 = pixel1
        self.pixel2 = pixel2
        self.shape = max_shape
        if pixel_corners is None:
            pixel_corners = self.get_pixel_corners(pixel1, pixel2, max_shape)
        self.pixel_corners = pixel_corners
     
     
    @classmethod
    def factory(cls, name, config = {}):
        cls = globals().get(name)
        if inspect.isclass(cls) and issubclass(cls, Detector):
            if issubclass(cls, NexusDetector):
                return cls(**config)
            ms=cls.shape if \
                not 'max_shape' in config else config['max_shape'] 
            p1=cls.pixel1 if \
                not 'pixel1' in config else config['pixel1'] 
            p2=cls.pixel2 if \
                not 'pixel2' in config else config['pixel2']
            pc=None if \
                not 'pixel_corners' in config else config['pixel_corners']
            return cls(p1,p2,ms,pc)
##            return cls(**config)

        else:
            raise RuntimeError(f'Detector {name} not supported')
    
    
    def get_pixel_corners(self, pixel1, pixel2, shape):
        '''
        h, w, corner index [A, B, C, D], coordinates [z, y, x]
        A D
        B C
        '''
        pixel_corners = np.zeros((shape[0], shape[1], 4, 3), dtype=np.float32)

        d1 = np.arange(shape[0] + 1, dtype=np.float32) * pixel1
        d2 = np.arange(shape[1] + 1, dtype=np.float32) * pixel2
        p2, p1 = np.meshgrid(d2, d1)
        
        pixel_corners[:,:, 0, 1] = p1[:-1, :-1]
        pixel_corners[:,:, 0, 2] = p2[:-1, :-1]
        pixel_corners[:,:, 1, 1] = p1[1:, :-1]
        pixel_corners[:,:, 1, 2] = p2[1:, :-1]
        pixel_corners[:,:, 2, 1] = p1[1:, 1:]
        pixel_corners[:,:, 2, 2] = p2[1:, 1:]
        pixel_corners[:,:, 3, 1] = p1[:-1, 1:]
        pixel_corners[:,:, 3, 2] = p2[:-1, 1:]
        return pixel_corners


class NexusDetector(Detector):
    def __init__(self, filename):
        if not h5py:
            raise RuntimeError('h5py module missing: NexusDetector is not supported') 
        
        def find_det(name, item):
            if item.attrs.get('NX_class') == 'NXdetector':
                return item
            
        with h5py.File(filename, 'r') as fh:
            det = fh.visititems(find_det)
            if det is None:
                raise RuntimeError(f'No NXdetector found in file: {filename}')
        
            pixel1, pixel2 = det['pixel_size'][()]
            shape = det['shape'][()]
            pixel_corners = det['pixel_corners'][()]
        super().__init__(pixel1, pixel2, shape, pixel_corners)
   

# Eiger detectors
class Eiger(Detector):
    shape = (10, 10)
    pixel1 = 75e-6
    pixel2 = 75e-6 
 
# Eiger1 detectors
class Eiger500k(Eiger):
    shape = (514, 1030)
    

class Eiger1M(Eiger):
    shape = (1065, 1030)


class Eiger4M(Eiger):
    shape = (2167, 2070)
    

class Eiger9M(Eiger):
    shape = (3269, 3110)


class Eiger16M(Eiger):
    shape = (4371, 4150)
    

# Eiger2 detectors
class Eiger2_250k(Eiger):
    shape = (512, 512)
    

class Eiger2_500k(Eiger):
    shape = (512, 1028)
    

class Eiger2_1M(Eiger):
    shape = (1062, 1028)
    
    
class Eiger2_4M(Eiger):
    shape = (2162, 2068)
    
    
class Eiger2_9M(Eiger):
    shape = (3262, 3108)
    
    
class Eiger2_16M(Eiger):
    shape = (4362, 4148)
  
  
# Eiger2 CdTe detectors
class Eiger2CdTe_500k(Eiger):
    shape = (512, 1028)
    

class Eiger2CdTe_1M(Eiger):
    shape = (1062, 1028)
    

class Eiger2CdTe_4M(Eiger):
    shape = (2162, 2068)
    
    
class Eiger2CdTe_9M(Eiger):
    shape = (3262, 3108)
    
    
class Eiger2CdTe_16M(Eiger):
    shape = (4362, 4148)
    

# Pilatus detectors
class Pilatus(Detector):
    shape = (10, 10)
    pixel1=172e-6
    pixel2=172e-6
        
        
class Pilatus1M(Pilatus):
    shape = (1043, 981)
    

class Pilatus2M(Pilatus):
    shape = (1679, 1475)
    
    
class Pilatus6M(Pilatus):
    shape = (2527, 2463)
    

class PilatusCdTe1M(Pilatus):
     shape = (1043, 981)


class PilatusCdTe2M(Pilatus):
    shape = (1679, 1475)
    

class Pilatus4(Detector):
    shape = (10, 10)
    pixel1=150e-6
    pixel2=150e-6
        
        
class Pilatus4_1M(Pilatus4):
    shape = (1080, 1033)
    
    
class Pilatus4_2M(Pilatus4):
    shape = (1630, 1553)
    
    
class Pilatus4_4M(Pilatus4):
    shape = (2180, 2073)
    
    
class Pilatus4_CdTe_1M(Pilatus4):
    shape = (1080, 1033)
    

class Pilatus4_CdTe_2M(Pilatus4):
    shape = (1630, 1553)
    
    
class Pilatus4_CdTe_4M(Pilatus4):
    shape = (2180, 2073)
