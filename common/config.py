import json
import logging

from omegaconf import OmegaConf


class Config:
    def __init__(self, args):
        self.config = {}
        
        self.args = args

        user_config = self._build_opt_list(self.args.options)   

        config = OmegaConf.load(self.args.cfg_path)           
        runner_config = self.build_runner_config(config, **user_config)
        model_config = self.build_model_config(config, **user_config)
        dataset_config = self.build_dataset_config(config, **user_config)

        # Override the default configuration with user options.
        self.config = OmegaConf.merge(  
            runner_config, model_config, dataset_config, user_config
        )
    

    def _build_opt_list(self, opts):
        opts_dot_list = self._convert_to_dot_list(opts)
        return OmegaConf.from_dotlist(opts_dot_list)
    
    @staticmethod
    def build_model_config(config, **kwargs):
        return {"model": config.model}

    @staticmethod
    def build_runner_config(config, **kwargs):
        return {"run": config.run}

    @staticmethod
    def build_dataset_config(config, **kwargs):
        dataset = config.get("dataset", None)
        if dataset is None:
            raise KeyError(
                "Expecting 'dataset' as the root key for dataset configuration."
            )
        
        return dict(dataset=dataset)
    
    @staticmethod
    def _convert_to_dot_list(opts):
        if opts is None:
            return []

        if not opts:
            return opts

        equal_syntax = ["=" in opt for opt in opts]
        if all(equal_syntax):
            return opts
        if any(equal_syntax):
            raise ValueError("Do not mix KEY=VALUE entries with KEY VALUE pairs in --options.")
        if len(opts) % 2 != 0:
            raise ValueError("--options expects KEY VALUE pairs; one value is missing.")

        return [f"{opt}={value}" for opt, value in zip(opts[0::2], opts[1::2])]
    
    def get_config(self):
        return self.config

    @property
    def run_cfg(self):
        return self.config.run

    @property
    def dataset_cfg(self):
        return self.config.dataset

    @property
    def model_cfg(self):
        return self.config.model

    def pretty_print(self):
        logging.info("\n=====  Running Parameters    =====")
        logging.info(self._convert_node_to_json(self.config.run))

        logging.info("\n======  Dataset Attributes  ======")
        logging.info(self._convert_node_to_json(self.config.dataset))

        logging.info(f"\n======  Model Attributes  ======")
        logging.info(self._convert_node_to_json(self.config.model))
    
    def _convert_node_to_json(self, node):
        container = OmegaConf.to_container(node, resolve=True)  
        return json.dumps(container, indent=4, sort_keys=True)  

    def to_dict(self):
        return OmegaConf.to_container(self.config, resolve=True)
