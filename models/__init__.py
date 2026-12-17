

def get_model(model_config, task='', decor_layers=None):

    if '/vit_dynpe/' in model_config.yaml_path:
        from .vit_dynpe import load_model as load_vit_dynpe_model
        model = load_vit_dynpe_model(model_config)
        print('Loaded ViT model with Dynamic PE')
    elif '/vit_droppe/' in model_config.yaml_path:
        from .vit_droppe import load_model as load_vit_droppe_model
        model = load_vit_droppe_model(model_config)
        print('Loaded ViT model with Dropout PE')
    elif '/vit_finetune/' in model_config.yaml_path:
        from .vit_finetune import load_model as load_vit_finetune_model
        model = load_vit_finetune_model(model_config)
        print('Loaded ViT model for finetuning with PE dropout')
    elif '/vit/' in model_config.yaml_path:
        from .vit import load_model as load_vit_model
        model = load_vit_model(model_config)
        print('Loaded ViT model')
    elif '/vit_nopos/' in model_config.yaml_path:
        from .vit_nopos import load_model as load_model_nopos
        model = load_model_nopos(model_config)
        print('Loaded ViT model without positional encoding')
    elif '/vit_sympos/' in model_config.yaml_path:
        from .vit_sympos import load_model as load_model_sympos
        model = load_model_sympos(model_config)
        print('Loaded ViT model with symmetric positional encoding')
    elif '/vit_wepe/' in model_config.yaml_path:
        from .vit_wepe import load_model as load_vit_wepe_model
        model = load_vit_wepe_model(model_config)
        print('Loaded ViT model with weighted positional encoding')
    elif '/vit_neighshuff/' in model_config.yaml_path:
        from .vit_neighshuff import load_model as load_vit_neighshuff_model
        model = load_vit_neighshuff_model(model_config)
        print('Loaded ViT model with Neighbor Shuffle')
    elif '/vit_irpe/' in model_config.yaml_path:
        from .vit_irpe import load_model as load_vit_irpe_model
        model = load_vit_irpe_model(model_config)
        print('Loaded ViT model with iRPE')
    elif '/vit_kprpe/' in model_config.yaml_path:
        from .vit_kprpe import load_model as load_vit_kprpe_model
        model = load_vit_kprpe_model(model_config, decor_layers)
        print('Loaded ViT model with KPRPE')
    elif '/vit_patchnorm/' in model_config.yaml_path:
        from .vit_patchnorm import load_model as load_vit_patchnorm_model
        model = load_vit_patchnorm_model(model_config)
        print('Loaded ViT model with Patch Norm weighted positional encoding')
    elif '/iresnet/' in model_config.yaml_path:
        from .iresnet import load_model as load_iresnet_model
        model = load_iresnet_model(model_config)
        print('Loaded iResNet model')
    elif '/iresnet_insightface/' in model_config.yaml_path:
        from .iresnet_insightface import load_model as load_iresnet_insightface_model
        model = load_iresnet_insightface_model(model_config)
        print('Loaded iResNet model')
    elif '/part_fvit/' in model_config.yaml_path:
        from .part_fvit import load_model as load_part_fvit_model
        model = load_part_fvit_model(model_config)
        print('Loaded PartFVIT model')
    elif '/swin/' in model_config.yaml_path:
        from .swin import load_model as load_swin_model
        model = load_swin_model(model_config)
        print('Loaded Swin model')
    elif '/swin_kprpe/' in model_config.yaml_path:
        from .swin_kprpe import load_model as load_swin_kprpe_model
        model = load_swin_kprpe_model(model_config)
        print('Loaded Swin model with KPRPE')
    elif '/sapiens_id' in model_config.yaml_path:
        from .sapiens_id import load_model as load_sapiens_kprpe_model
        model = load_sapiens_kprpe_model(model_config)
        print('Loaded Sapiens ID model')
    else:
        raise NotImplementedError(f"Model {model_config.yaml_path} not implemented")
    if model_config.start_from:
        model.load_state_dict_from_path(model_config.start_from)

    if model_config.freeze:
        for param in model.parameters():
            param.requires_grad = False

    return model
