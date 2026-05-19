from data.multimodal import MultimodalParquetBuilder
from data.openmm.env import OpenMMEnv


class OpenMMBuilder(MultimodalParquetBuilder):
    env_cls = OpenMMEnv
