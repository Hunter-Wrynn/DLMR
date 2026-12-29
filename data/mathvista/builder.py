from data.mathvista.env import MathVistaEnv
from data.multimodal import MultimodalParquetBuilder


class MathVistaBuilder(MultimodalParquetBuilder):
    env_cls = MathVistaEnv
