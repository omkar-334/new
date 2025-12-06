# utils/hooks.py


class ActivationHook:
    """
    Stores output activations of a given module.
    """

    def __init__(self, module):
        self.activation = None
        self.hook = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inputs, output):
        self.activation = output

    def close(self):
        self.hook.remove()


class GradHook:
    """
    Stores activation + gradient wrt activation for a layer.
    Used for GradCAM.
    """

    def __init__(self, module):
        self.activation = None
        self.gradient = None

        self.fwd = module.register_forward_hook(self._fwd_hook)
        self.bwd = module.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inputs, output):
        self.activation = output

    def _bwd_hook(self, module, grad_input, grad_output):
        # grad_output = gradients wrt module outputs
        self.gradient = grad_output[0]

    def close(self):
        self.fwd.remove()
        self.bwd.remove()
