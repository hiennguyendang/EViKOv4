"""DenseSwin2 (Swin + Dense-Adapter, biến thể của nhóm) — trích nguyên văn từ code/DenseSwin2.ipynb.

Backbone Swin Transformer 3D (kiểu MONAI SwinUNETR SwinViT) được ĐÓNG BĂNG, chèn
`SwinDenseAdapter` (conv3d + channel/spatial attention, dense-style prev-history) vào mọi
Swin block. Chỉ adapter + head phân loại được train (PEFT).

Pretrained: notebook nạp trọng số SwinUNETR SuPreM tại
    /network-volume/hieupt-data/pretrained/supervised_suprem_swinunetr_2100.pth
(KHÔNG phải vit_base in21k). build_model đọc đường dẫn này qua cfg.model_kwargs['pretrain_path']
(mặc định = path trên); nếu None thì train backbone from scratch (freeze ngẫu nhiên).

Cấu hình adapter mặc định = ablation_id=11 của notebook: adapter_mode='conv_only',
pre_adapter_mode='conv_channel', post_adapter_mode='conv_spatial', conv_dim=8, window=2,
dropout_adapter=0.3.
"""

import math
import enum
import itertools
from typing import Any, Callable, TypeVar, Union
from collections import namedtuple
from collections.abc import Sequence, Iterable, Hashable, Collection, Mapping
from keyword import iskeyword
from textwrap import dedent, indent

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm
from einops import rearrange


# ======================================================================================
# ==== PHẦN DƯỚI ĐÂY COPY NGUYÊN VĂN TỪ DenseSwin2.ipynb (helpers + model + create fns) ==
# ======================================================================================


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    """Tensor initialization with truncated normal distribution.
    Based on:
    https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    https://github.com/rwightman/pytorch-image-models

    Args:
       tensor: an n-dimensional `torch.Tensor`.
       mean: the mean of the normal distribution.
       std: the standard deviation of the normal distribution.
       a: the minimum cutoff value.
       b: the maximum cutoff value.
    """

    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Tensor initialization with truncated normal distribution.
    Based on:
    https://github.com/rwightman/pytorch-image-models

    Args:
       tensor: an n-dimensional `torch.Tensor`
       mean: the mean of the normal distribution
       std: the standard deviation of the normal distribution
       a: the minimum cutoff value
       b: the maximum cutoff value
    """

    if std <= 0:
        raise ValueError("the standard deviation should be greater than zero.")

    if a >= b:
        raise ValueError("minimum cutoff value (a) should be smaller than maximum cutoff value (b).")

    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


# ## Utils

# In[9]:


T = TypeVar("T")


def is_variable(name):
    """Returns True if `name` is a valid Python variable name and also not a keyword."""
    return name.isidentifier() and not iskeyword(name)


class ComponentStore:
    """
    Represents a storage object for other objects (specifically functions) keyed to a name with a description.

    These objects act as global named places for storing components for objects parameterised by component names.
    Typically this is functions although other objects can be added. Printing a component store will produce a
    list of members along with their docstring information if present.

    Example:

    .. code-block:: python

        TestStore = ComponentStore("Test Store", "A test store for demo purposes")

        @TestStore.add_def("my_func_name", "Some description of your function")
        def _my_func(a, b):
            '''A description of your function here.'''
            return a * b

        print(TestStore)  # will print out name, description, and 'my_func_name' with the docstring

        func = TestStore["my_func_name"]
        result = func(7, 6)

    """

    _Component = namedtuple("_Component", ("description", "value"))  # internal value pair

    def __init__(self, name: str, description: str) -> None:
        self.components: dict[str, ComponentStore._Component] = {}
        self.name: str = name
        self.description: str = description

        self.__doc__ = f"Component Store '{name}': {description}\n{self.__doc__ or ''}".strip()

    def add(self, name: str, desc: str, value: T) -> T:
        """Store the object `value` under the name `name` with description `desc`."""
        if not is_variable(name):
            raise ValueError("Name of component must be valid Python identifier")

        self.components[name] = self._Component(desc, value)
        return value

    def add_def(self, name: str, desc: str) -> Callable:
        """Returns a decorator which stores the decorated function under `name` with description `desc`."""

        def deco(func):
            """Decorator to add a function to a store."""
            return self.add(name, desc, func)

        return deco

    @property
    def names(self) -> tuple[str, ...]:
        """
        Produces all factory names.
        """

        return tuple(self.components)

    def __contains__(self, name: str) -> bool:
        """Returns True if the given name is stored."""
        return name in self.components

    def __len__(self) -> int:
        """Returns the number of stored components."""
        return len(self.components)

    def __iter__(self) -> Iterable:
        """Yields name/component pairs."""
        for k, v in self.components.items():
            yield k, v.value

    def __str__(self):
        result = f"Component Store '{self.name}': {self.description}\nAvailable components:"
        for k, v in self.components.items():
            result += f"\n* {k}:"

            if hasattr(v.value, "__doc__") and v.value.__doc__:
                doc = indent(dedent(v.value.__doc__.lstrip("\n").rstrip()), "    ")
                result += f"\n{doc}\n"
            else:
                result += f" {v.description}"

        return result

    def __getattr__(self, name: str) -> Any:
        """Returns the stored object under the given name."""
        if name in self.components:
            return self.components[name].value
        else:
            return self.__getattribute__(name)

    def __getitem__(self, name: str) -> Any:
        """Returns the stored object under the given name."""
        if name in self.components:
            return self.components[name].value
        else:
            raise ValueError(f"Component '{name}' not found")


# In[10]:


def ensure_tuple_rep(tup: Any, dim: int) -> tuple[Any, ...]:
    """
    Returns a copy of `tup` with `dim` values by either shortened or duplicated input.

    Raises:
        ValueError: When ``tup`` is a sequence and ``tup`` length is not ``dim``.

    Examples::

        >>> ensure_tuple_rep(1, 3)
        (1, 1, 1)
        >>> ensure_tuple_rep(None, 3)
        (None, None, None)
        >>> ensure_tuple_rep('test', 3)
        ('test', 'test', 'test')
        >>> ensure_tuple_rep([1, 2, 3], 3)
        (1, 2, 3)
        >>> ensure_tuple_rep(range(3), 3)
        (0, 1, 2)
        >>> ensure_tuple_rep([1, 2], 3)
        ValueError: Sequence must have length 3, got length 2.

    """
    if isinstance(tup, torch.Tensor):
        tup = tup.detach().cpu().numpy()
    if isinstance(tup, np.ndarray):
        tup = tup.tolist()
    if not issequenceiterable(tup):
        return (tup,) * dim
    if len(tup) == dim:
        return tuple(tup)

    raise ValueError(f"Sequence must have length {dim}, got {len(tup)}.")

def issequenceiterable(obj: Any) -> bool:
    """
    Determine if the object is an iterable sequence and is not a string.
    """
    try:
        if hasattr(obj, "ndim") and obj.ndim == 0:
            return False  # a 0-d tensor is not iterable
    except Exception:
        return False
    return isinstance(obj, Iterable) and not isinstance(obj, (str, bytes))


# In[11]:


def look_up_option(
    opt_str: Hashable,
    supported: Collection | enum.EnumMeta,
    default: Any = "no_default",
    print_all_options: bool = True,
) -> Any:
    """
    Look up the option in the supported collection and return the matched item.
    Raise a value error possibly with a guess of the closest match.

    Args:
        opt_str: The option string or Enum to look up.
        supported: The collection of supported options, it can be list, tuple, set, dict, or Enum.
        default: If it is given, this method will return `default` when `opt_str` is not found,
            instead of raising a `ValueError`. Otherwise, it defaults to `"no_default"`,
            so that the method may raise a `ValueError`.
        print_all_options: whether to print all available options when `opt_str` is not found. Defaults to True

    Examples:

    .. code-block:: python

        from enum import Enum
        from monai.utils import look_up_option
        class Color(Enum):
            RED = "red"
            BLUE = "blue"
        look_up_option("red", Color)  # <Color.RED: 'red'>
        look_up_option(Color.RED, Color)  # <Color.RED: 'red'>
        look_up_option("read", Color)
        # ValueError: By 'read', did you mean 'red'?
        # 'read' is not a valid option.
        # Available options are {'blue', 'red'}.
        look_up_option("red", {"red", "blue"})  # "red"

    Adapted from https://github.com/NifTK/NiftyNet/blob/v0.6.0/niftynet/utilities/util_common.py#L249
    """
    if not isinstance(opt_str, Hashable):
        raise ValueError(f"Unrecognized option type: {type(opt_str)}:{opt_str}.")
    if isinstance(opt_str, str):
        opt_str = opt_str.strip()
    if isinstance(supported, enum.EnumMeta):
        if isinstance(opt_str, str) and opt_str in {item.value for item in supported}:  # type: ignore
            # such as: "example" in MyEnum
            return supported(opt_str)
        if isinstance(opt_str, enum.Enum) and opt_str in supported:
            # such as: MyEnum.EXAMPLE in MyEnum
            return opt_str
    elif isinstance(supported, Mapping) and opt_str in supported:
        # such as: MyDict[key]
        return supported[opt_str]
    elif isinstance(supported, Collection) and opt_str in supported:
        return opt_str

    if default != "no_default":
        return default

    # find a close match
    set_to_check: set
    if isinstance(supported, enum.EnumMeta):
        set_to_check = {item.value for item in supported}  # type: ignore
    else:
        set_to_check = set(supported) if supported is not None else set()
    if not set_to_check:
        raise ValueError(f"No options available: {supported}.")
    edit_dists = {}
    opt_str = f"{opt_str}"
    for key in set_to_check:
        edit_dist = damerau_levenshtein_distance(f"{key}", opt_str)
        if edit_dist <= 3:
            edit_dists[key] = edit_dist

    supported_msg = f"Available options are {set_to_check}.\n" if print_all_options else ""
    if edit_dists:
        guess_at_spelling = min(edit_dists, key=edit_dists.get)  # type: ignore
        raise ValueError(
            f"By '{opt_str}', did you mean '{guess_at_spelling}'?\n"
            + f"'{opt_str}' is not a valid value.\n"
            + supported_msg
        )
    raise ValueError(f"Unsupported option '{opt_str}', " + supported_msg)


# ## Factories

# In[12]:


class LayerFactory(ComponentStore):
    """
    Factory object for creating layers, this uses given factory functions to actually produce the types or constructing
    callables. These functions are referred to by name and can be added at any time.
    """

    def __init__(self, name: str, description: str) -> None:
        super().__init__(name, description)
        self.__doc__ = (
            f"Layer Factory '{name}': {description}\n".strip()
            + "\nPlease see :py:class:`monai.networks.layers.split_args` for additional args parsing."
            + "\n\nThe supported members are:"
        )

    def add_factory_callable(self, name: str, func: Callable, desc: str | None = None) -> None:
        """
        Add the factory function to this object under the given name, with optional description.
        """
        description: str = desc or func.__doc__ or ""
        self.add(name.upper(), description, func)
        # append name to the docstring
        assert self.__doc__ is not None
        self.__doc__ += f"{', ' if len(self.names)>1 else ' '}``{name}``"

    def add_factory_class(self, name: str, cls: type, desc: str | None = None) -> None:
        """
        Adds a factory function which returns the supplied class under the given name, with optional description.
        """
        self.add_factory_callable(name, lambda x=None: cls, desc)

    def factory_function(self, name: str) -> Callable:
        """
        Decorator for adding a factory function with the given name.
        """

        def _add(func: Callable) -> Callable:
            self.add_factory_callable(name, func)
            return func

        return _add

    def get_constructor(self, factory_name: str, *args) -> Any:
        """
        Get the constructor for the given factory name and arguments.

        Raises:
            TypeError: When ``factory_name`` is not a ``str``.

        """

        if not isinstance(factory_name, str):
            raise TypeError(f"factory_name must a str but is {type(factory_name).__name__}.")

        component = look_up_option(factory_name.upper(), self.components)

        return component.value(*args)

    def __getitem__(self, args) -> Any:
        """
        Get the given name or name/arguments pair. If `args` is a callable it is assumed to be the constructor
        itself and is returned, otherwise it should be the factory name or a pair containing the name and arguments.
        """

        # `args[0]` is actually a type or constructor
        if callable(args):
            return args

        # `args` is a factory name or a name with arguments
        if isinstance(args, str):
            name_obj, args = args, ()
        else:
            name_obj, *args = args

        return self.get_constructor(name_obj, *args)

    def __getattr__(self, key):
        """
        If `key` is a factory name, return it, otherwise behave as inherited. This allows referring to factory names
        as if they were constants, eg. `Fact.FOO` for a factory Fact with factory function foo.
        """

        if key in self.components:
            return key

        return super().__getattribute__(key)

        
def split_args(args):
    """
    Split arguments in a way to be suitable for using with the factory types. If `args` is a string it's interpreted as
    the type name.

    Args:
        args (str or a tuple of object name and kwarg dict): input arguments to be parsed.

    Raises:
        TypeError: When ``args`` type is not in ``Union[str, Tuple[Union[str, Callable], dict]]``.

    Examples::

        >>> act_type, args = split_args("PRELU")
        >>> monai.networks.layers.Act[act_type]
        <class 'torch.nn.modules.activation.PReLU'>

        >>> act_type, args = split_args(("PRELU", {"num_parameters": 1, "init": 0.25}))
        >>> monai.networks.layers.Act[act_type](**args)
        PReLU(num_parameters=1)

    """

    if isinstance(args, str):
        return args, {}
    name_obj, name_args = args

    if not (isinstance(name_obj, str) or callable(name_obj)) or not isinstance(name_args, dict):
        msg = "Layer specifiers must be single strings or pairs of the form (name/object-types, argument dict)"
        raise TypeError(msg)

    return name_obj, name_args


Act = LayerFactory(name="Activation layers", description="Factory for creating activation layers.")
Conv = LayerFactory(name="Convolution layers", description="Factory for creating convolution layers.")

Act.add_factory_class("elu", nn.modules.ELU)
Act.add_factory_class("relu", nn.modules.ReLU)
Act.add_factory_class("leakyrelu", nn.modules.LeakyReLU)
Act.add_factory_class("prelu", nn.modules.PReLU)
Act.add_factory_class("relu6", nn.modules.ReLU6)
Act.add_factory_class("selu", nn.modules.SELU)
Act.add_factory_class("celu", nn.modules.CELU)
Act.add_factory_class("gelu", nn.modules.GELU)
Act.add_factory_class("sigmoid", nn.modules.Sigmoid)
Act.add_factory_class("tanh", nn.modules.Tanh)
Act.add_factory_class("softmax", nn.modules.Softmax)
Act.add_factory_class("logsoftmax", nn.modules.LogSoftmax)

@Act.factory_function("swish")
def swish_factory():
    """
    Swish activation layer.

    Returns:
        Swish
    """
    from monai.networks.blocks.activation import Swish

    return Swish


@Act.factory_function("memswish")
def memswish_factory():
    """
    Memory efficient swish activation layer.

    Returns:
        MemoryEfficientSwish
    """
    from monai.networks.blocks.activation import MemoryEfficientSwish

    return MemoryEfficientSwish


@Act.factory_function("mish")
def mish_factory():
    """
    Mish activation layer.

    Returns:
        Mish
    """
    from monai.networks.blocks.activation import Mish

    return Mish


@Act.factory_function("geglu")
def geglu_factory():
    """
    GEGLU activation layer.

    Returns:
        GEGLU
    """
    from monai.networks.blocks.activation import GEGLU

    return GEGLU

@Conv.factory_function("conv")
def conv_factory(dim: int) -> type[nn.Conv1d | nn.Conv2d | nn.Conv3d]:
    """
    Convolutional layers in 1,2,3 dimensions.

    Args:
        dim: desired dimension of the convolutional layer

    Returns:
        Conv[dim]d
    """
    types = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
    return types[dim - 1]


# ## layers

# In[13]:


def get_act_layer(name: tuple | str):
    """
    Create an activation layer instance.

    For example, to create activation layers:

    .. code-block:: python

        from monai.networks.layers import get_act_layer

        s_layer = get_act_layer(name="swish")
        p_layer = get_act_layer(name=("prelu", {"num_parameters": 1, "init": 0.25}))

    Args:
        name: an activation type string or a tuple of type string and parameters.
    """
    if name == "":
        return torch.nn.Identity()
    act_name, act_args = split_args(name)
    act_type = Act[act_name]
    return act_type(**act_args)


# In[14]:


class DropPath(nn.Module):
    """Stochastic drop paths per sample for residual blocks.
    Based on:
    https://github.com/rwightman/pytorch-image-models
    """

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        """
        Args:
            drop_prob: drop path probability.
            scale_by_keep: scaling by non-dropped probability.
        """
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

        if not (0 <= drop_prob <= 1):
            raise ValueError("Drop path prob should be between 0 and 1.")

    def drop_path(self, x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
        if drop_prob == 0.0 or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    def forward(self, x):
        return self.drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


# ## Blocks

# ### MLP

# In[15]:


SUPPORTED_DROPOUT_MODE = {"vit", "swin", "vista3d"}


class Mlp(nn.Module):
    """
    A multi-layer perceptron block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
        self, hidden_size: int, mlp_dim: int, dropout_rate: float = 0.0, act: tuple | str = "GELU", dropout_mode="vit"
    ) -> None:
        """
        Args:
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer. If 0, `hidden_size` will be used.
            dropout_rate: fraction of the input units to drop.
            act: activation type and arguments. Defaults to GELU. Also supports "GEGLU" and others.
            dropout_mode: dropout mode, can be "vit" or "swin".
                "vit" mode uses two dropout instances as implemented in
                https://github.com/google-research/vision_transformer/blob/main/vit_jax/models.py#L87
                "swin" corresponds to one instance as implemented in
                https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_mlp.py#L23
                "vista3d" mode does not use dropout.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")
        mlp_dim = mlp_dim or hidden_size
        act_name, _ = split_args(act)
        self.linear1 = nn.Linear(hidden_size, mlp_dim) if act_name != "GEGLU" else nn.Linear(hidden_size, mlp_dim * 2)
        self.linear2 = nn.Linear(mlp_dim, hidden_size)
        self.fn = get_act_layer(act)
        # Use Union[nn.Dropout, nn.Identity] for type annotations
        self.drop1: Union[nn.Dropout, nn.Identity]
        self.drop2: Union[nn.Dropout, nn.Identity]

        dropout_opt = look_up_option(dropout_mode, SUPPORTED_DROPOUT_MODE)
        if dropout_opt == "vit":
            self.drop1 = nn.Dropout(dropout_rate)
            self.drop2 = nn.Dropout(dropout_rate)
        elif dropout_opt == "swin":
            self.drop1 = nn.Dropout(dropout_rate)
            self.drop2 = self.drop1
        elif dropout_opt == "vista3d":
            self.drop1 = nn.Identity()
            self.drop2 = nn.Identity()
        else:
            raise ValueError(f"dropout_mode should be one of {SUPPORTED_DROPOUT_MODE}")

    def forward(self, x):
        x = self.fn(self.linear1(x))
        x = self.drop1(x)
        x = self.linear2(x)
        x = self.drop2(x)
        return x


# ### Patch Emb

# In[16]:


class PatchEmbed(nn.Module):
    """
    Patch embedding block based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

    Unlike ViT patch embedding block: (1) input is padded to satisfy window size requirements (2) normalized if
    specified (3) position embedding is not used.

    Example::

        >>> from monai.networks.blocks import PatchEmbed
        >>> PatchEmbed(patch_size=2, in_chans=1, embed_dim=48, norm_layer=nn.LayerNorm, spatial_dims=3)
    """

    def __init__(
        self,
        patch_size: Sequence[int] | int = 2,
        in_chans: int = 1,
        embed_dim: int = 48,
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        spatial_dims: int = 3,
    ) -> None:
        """
        Args:
            patch_size: dimension of patch size.
            in_chans: dimension of input channels.
            embed_dim: number of linear projection output channels.
            norm_layer: normalization layer.
            spatial_dims: spatial dimension.
        """

        super().__init__()

        if spatial_dims not in (2, 3):
            raise ValueError("spatial dimension should be 2 or 3.")

        patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = Conv[Conv.CONV, spatial_dims](
            in_channels=in_chans, out_channels=embed_dim, kernel_size=patch_size, stride=patch_size
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x_shape = x.size()
        if len(x_shape) == 5:
            _, _, d, h, w = x_shape
            if w % self.patch_size[2] != 0:
                x = F.pad(x, (0, self.patch_size[2] - w % self.patch_size[2]))
            if h % self.patch_size[1] != 0:
                x = F.pad(x, (0, 0, 0, self.patch_size[1] - h % self.patch_size[1]))
            if d % self.patch_size[0] != 0:
                x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - d % self.patch_size[0]))

        elif len(x_shape) == 4:
            _, _, h, w = x_shape
            if w % self.patch_size[1] != 0:
                x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
            if h % self.patch_size[0] != 0:
                x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))

        x = self.proj(x)
        if self.norm is not None:
            x_shape = x.size()
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            if len(x_shape) == 5:
                d, wh, ww = x_shape[2], x_shape[3], x_shape[4]
                x = x.transpose(1, 2).view(-1, self.embed_dim, d, wh, ww)
            elif len(x_shape) == 4:
                wh, ww = x_shape[2], x_shape[3]
                x = x.transpose(1, 2).view(-1, self.embed_dim, wh, ww)
        return x


# ## Swin Backbone

# In[17]:


def window_partition(x, window_size):
    """window partition operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        x: input tensor.
        window_size: local window size.
    """
    x_shape = x.size()  # length 4 or 5 only
    if len(x_shape) == 5:
        b, d, h, w, c = x_shape
        x = x.view(
            b,
            d // window_size[0],
            window_size[0],
            h // window_size[1],
            window_size[1],
            w // window_size[2],
            window_size[2],
            c,
        )
        windows = (
            x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, window_size[0] * window_size[1] * window_size[2], c)
        )
    else:  # if len(x_shape) == 4:
        b, h, w, c = x.shape
        x = x.view(b, h // window_size[0], window_size[0], w // window_size[1], window_size[1], c)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0] * window_size[1], c)

    return windows


def window_reverse(windows, window_size, dims):
    """window reverse operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        windows: windows tensor.
        window_size: local window size.
        dims: dimension values.
    """
    if len(dims) == 4:
        b, d, h, w = dims
        x = windows.view(
            b,
            d // window_size[0],
            h // window_size[1],
            w // window_size[2],
            window_size[0],
            window_size[1],
            window_size[2],
            -1,
        )
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, d, h, w, -1)

    elif len(dims) == 3:
        b, h, w = dims
        x = windows.view(b, h // window_size[0], w // window_size[1], window_size[0], window_size[1], -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


def get_window_size(x_size, window_size, shift_size=None):
    """Computing window size based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        x_size: input size.
        window_size: local window size.
        shift_size: window shifting size.
    """

    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


class WindowAttention(nn.Module):
    """
    Window based multi-head self attention module with relative position bias based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            qkv_bias: add a learnable bias to query, key, value.
            attn_drop: attention dropout rate.
            proj_drop: dropout rate of output.
        """

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        mesh_args = torch.meshgrid.__kwdefaults__

        if len(self.window_size) == 3:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(
                    (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1),
                    num_heads,
                )
            )
            coords_d = torch.arange(self.window_size[0])
            coords_h = torch.arange(self.window_size[1])
            coords_w = torch.arange(self.window_size[2])
            if mesh_args is not None:
                coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w, indexing="ij"))
            else:
                coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.window_size[0] - 1
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 2] += self.window_size[2] - 1
            relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
            relative_coords[:, :, 1] *= 2 * self.window_size[2] - 1
        elif len(self.window_size) == 2:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
            )
            coords_h = torch.arange(self.window_size[0])
            coords_w = torch.arange(self.window_size[1])
            if mesh_args is not None:
                coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
            else:
                coords = torch.stack(torch.meshgrid(coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.window_size[0] - 1
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.clone()[:n, :n].reshape(-1)  # type: ignore[operator]
        ].reshape(n, n, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn).to(v.dtype)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer block based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        shift_size: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: str = "GELU",
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            shift_size: window shift size.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            drop_path: stochastic depth rate.
            act_layer: activation layer.
            norm_layer: normalization layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
        """

        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=self.window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(hidden_size=dim, mlp_dim=mlp_hidden_dim, act=act_layer, dropout_rate=drop, dropout_mode="swin")

    def forward_part1(self, x, mask_matrix):
        x_shape = x.size()
        x = self.norm1(x)
        if len(x_shape) == 5:
            b, d, h, w, c = x.shape
            window_size, shift_size = get_window_size((d, h, w), self.window_size, self.shift_size)
            pad_l = pad_t = pad_d0 = 0
            pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
            pad_b = (window_size[1] - h % window_size[1]) % window_size[1]
            pad_r = (window_size[2] - w % window_size[2]) % window_size[2]
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b, pad_d0, pad_d1))
            _, dp, hp, wp, _ = x.shape
            dims = [b, dp, hp, wp]

        else:  # elif len(x_shape) == 4
            b, h, w, c = x.shape
            window_size, shift_size = get_window_size((h, w), self.window_size, self.shift_size)
            pad_l = pad_t = 0
            pad_b = (window_size[0] - h % window_size[0]) % window_size[0]
            pad_r = (window_size[1] - w % window_size[1]) % window_size[1]
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
            _, hp, wp, _ = x.shape
            dims = [b, hp, wp]

        if any(i > 0 for i in shift_size):
            if len(x_shape) == 5:
                shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            elif len(x_shape) == 4:
                shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        x_windows = window_partition(shifted_x, window_size)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, *(window_size + (c,)))
        shifted_x = window_reverse(attn_windows, window_size, dims)
        if any(i > 0 for i in shift_size):
            if len(x_shape) == 5:
                x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
            elif len(x_shape) == 4:
                x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        else:
            x = shifted_x

        if len(x_shape) == 5:
            if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
                x = x[:, :d, :h, :w, :].contiguous()
        elif len(x_shape) == 4:
            if pad_r > 0 or pad_b > 0:
                x = x[:, :h, :w, :].contiguous()

        return x

    def forward_part2(self, x):
        return self.drop_path(self.mlp(self.norm2(x)))

    def load_from(self, weights, n_block, layer):
        root = f"module.{layer}.0.blocks.{n_block}."
        block_names = [
            "norm1.weight",
            "norm1.bias",
            "attn.relative_position_bias_table",
            "attn.relative_position_index",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "norm2.weight",
            "norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ]
        with torch.no_grad():
            self.norm1.weight.copy_(weights["state_dict"][root + block_names[0]])
            self.norm1.bias.copy_(weights["state_dict"][root + block_names[1]])
            self.attn.relative_position_bias_table.copy_(weights["state_dict"][root + block_names[2]])
            self.attn.relative_position_index.copy_(weights["state_dict"][root + block_names[3]])  # type: ignore[operator]
            self.attn.qkv.weight.copy_(weights["state_dict"][root + block_names[4]])
            self.attn.qkv.bias.copy_(weights["state_dict"][root + block_names[5]])
            self.attn.proj.weight.copy_(weights["state_dict"][root + block_names[6]])
            self.attn.proj.bias.copy_(weights["state_dict"][root + block_names[7]])
            self.norm2.weight.copy_(weights["state_dict"][root + block_names[8]])
            self.norm2.bias.copy_(weights["state_dict"][root + block_names[9]])
            self.mlp.linear1.weight.copy_(weights["state_dict"][root + block_names[10]])
            self.mlp.linear1.bias.copy_(weights["state_dict"][root + block_names[11]])
            self.mlp.linear2.weight.copy_(weights["state_dict"][root + block_names[12]])
            self.mlp.linear2.bias.copy_(weights["state_dict"][root + block_names[13]])

    def forward(self, x, mask_matrix):
        shortcut = x
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part1, x, mask_matrix, use_reentrant=False)
        else:
            x = self.forward_part1(x, mask_matrix)
        x = shortcut + self.drop_path(x)
        if self.use_checkpoint:
            x = x + checkpoint.checkpoint(self.forward_part2, x, use_reentrant=False)
        else:
            x = x + self.forward_part2(x)
        return x


class PatchMergingV2(nn.Module):
    """
    Patch merging layer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(self, dim: int, norm_layer: type[LayerNorm] = nn.LayerNorm, spatial_dims: int = 3) -> None:
        """
        Args:
            dim: number of feature channels.
            norm_layer: normalization layer.
            spatial_dims: number of spatial dims.
        """

        super().__init__()
        self.dim = dim
        if spatial_dims == 3:
            self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(8 * dim)
        elif spatial_dims == 2:
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(4 * dim)

    def forward(self, x):
        x_shape = x.size()
        if len(x_shape) == 5:
            b, d, h, w, c = x_shape
            pad_input = (h % 2 == 1) or (w % 2 == 1) or (d % 2 == 1)
            if pad_input:
                x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2, 0, d % 2))
            x = torch.cat(
                [x[:, i::2, j::2, k::2, :] for i, j, k in itertools.product(range(2), range(2), range(2))], -1
            )

        elif len(x_shape) == 4:
            b, h, w, c = x_shape
            pad_input = (h % 2 == 1) or (w % 2 == 1)
            if pad_input:
                x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
            x = torch.cat([x[:, j::2, i::2, :] for i, j in itertools.product(range(2), range(2))], -1)

        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchMerging(PatchMergingV2):
    """The `PatchMerging` module previously defined in v0.9.0."""

    def forward(self, x):
        x_shape = x.size()
        if len(x_shape) == 4:
            return super().forward(x)
        if len(x_shape) != 5:
            raise ValueError(f"expecting 5D x, got {x.shape}.")
        b, d, h, w, c = x_shape
        pad_input = (h % 2 == 1) or (w % 2 == 1) or (d % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2, 0, d % 2))
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 1::2, 0::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


MERGING_MODE = {"merging": PatchMerging, "mergingv2": PatchMergingV2}


def compute_mask(dims, window_size, shift_size, device):
    """Computing region masks based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        dims: dimension values.
        window_size: local window size.
        shift_size: shift size.
        device: device.
    """

    cnt = 0

    if len(dims) == 3:
        d, h, w = dims
        img_mask = torch.zeros((1, d, h, w, 1), device=device)
        for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
            for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
                for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                    img_mask[:, d, h, w, :] = cnt
                    cnt += 1

    elif len(dims) == 2:
        h, w = dims
        img_mask = torch.zeros((1, h, w, 1), device=device)
        for h in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
            for w in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
                img_mask[:, h, w, :] = cnt
                cnt += 1

    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

    return attn_mask


class BasicLayer(nn.Module):
    """
    Basic Swin Transformer layer in one stage based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: list,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        downsample: nn.Module | None = None,
        use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            depth: number of layers in each stage.
            num_heads: number of attention heads.
            window_size: local window size.
            drop_path: stochastic depth rate.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            norm_layer: normalization layer.
            downsample: an optional downsampling layer at the end of the layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
        """

        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.no_shift = tuple(0 for i in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=self.window_size,
                    shift_size=self.no_shift if (i % 2 == 0) else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                )
                for i in range(depth)
            ]
        )
        self.downsample = downsample
        if callable(self.downsample):
            self.downsample = downsample(dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size))

    def forward(self, x):
        x_shape = x.size()
        if len(x_shape) == 5:
            b, c, d, h, w = x_shape
            window_size, shift_size = get_window_size((d, h, w), self.window_size, self.shift_size)
            x = rearrange(x, "b c d h w -> b d h w c")
            dp = int(np.ceil(d / window_size[0])) * window_size[0]
            hp = int(np.ceil(h / window_size[1])) * window_size[1]
            wp = int(np.ceil(w / window_size[2])) * window_size[2]
            attn_mask = compute_mask([dp, hp, wp], window_size, shift_size, x.device)
            for blk in self.blocks:
                x = blk(x, attn_mask)
            x = x.view(b, d, h, w, -1)
            if self.downsample is not None:
                x = self.downsample(x)
            x = rearrange(x, "b d h w c -> b c d h w")

        elif len(x_shape) == 4:
            b, c, h, w = x_shape
            window_size, shift_size = get_window_size((h, w), self.window_size, self.shift_size)
            x = rearrange(x, "b c h w -> b h w c")
            hp = int(np.ceil(h / window_size[0])) * window_size[0]
            wp = int(np.ceil(w / window_size[1])) * window_size[1]
            attn_mask = compute_mask([hp, wp], window_size, shift_size, x.device)
            for blk in self.blocks:
                x = blk(x, attn_mask)
            x = x.view(b, h, w, -1)
            if self.downsample is not None:
                x = self.downsample(x)
            x = rearrange(x, "b h w c -> b c h w")
        return x


class SwinTransformer(nn.Module):
    """
    Swin Transformer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        in_chans: int,
        embed_dim: int,
        window_size: Sequence[int],
        patch_size: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        patch_norm: bool = False,
        use_checkpoint: bool = False,
        spatial_dims: int = 3,
        downsample="merging",
        use_v2=False,
    ) -> None:
        """
        Args:
            in_chans: dimension of input channels.
            embed_dim: number of linear projection output channels.
            window_size: local window size.
            patch_size: patch size.
            depths: number of layers in each stage.
            num_heads: number of attention heads.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop_rate: dropout rate.
            attn_drop_rate: attention dropout rate.
            drop_path_rate: stochastic depth rate.
            norm_layer: normalization layer.
            patch_norm: add normalization after patch embedding.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            spatial_dims: spatial dimension.
            downsample: module used for downsampling, available options are `"mergingv2"`, `"merging"` and a
                user-specified `nn.Module` following the API defined in :py:class:`monai.networks.nets.PatchMerging`.
                The default is currently `"merging"` (the original version defined in v0.9.0).
            use_v2: using swinunetr_v2, which adds a residual convolution block at the beginning of each swin stage.
        """

        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.window_size = window_size
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,  # type: ignore
            spatial_dims=spatial_dims,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.use_v2 = use_v2
        self.layers1 = nn.ModuleList()
        self.layers2 = nn.ModuleList()
        self.layers3 = nn.ModuleList()
        self.layers4 = nn.ModuleList()
        if self.use_v2:
            self.layers1c = nn.ModuleList()
            self.layers2c = nn.ModuleList()
            self.layers3c = nn.ModuleList()
            self.layers4c = nn.ModuleList()
        down_sample_mod = look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                downsample=down_sample_mod,
                use_checkpoint=use_checkpoint,
            )
            if i_layer == 0:
                self.layers1.append(layer)
            elif i_layer == 1:
                self.layers2.append(layer)
            elif i_layer == 2:
                self.layers3.append(layer)
            elif i_layer == 3:
                self.layers4.append(layer)
            if self.use_v2:
                layerc = UnetrBasicBlock(
                    spatial_dims=spatial_dims,
                    in_channels=embed_dim * 2**i_layer,
                    out_channels=embed_dim * 2**i_layer,
                    kernel_size=3,
                    stride=1,
                    norm_name="instance",
                    res_block=True,
                )
                if i_layer == 0:
                    self.layers1c.append(layerc)
                elif i_layer == 1:
                    self.layers2c.append(layerc)
                elif i_layer == 2:
                    self.layers3c.append(layerc)
                elif i_layer == 3:
                    self.layers4c.append(layerc)

        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))

    def proj_out(self, x, normalize=False):
        if normalize:
            x_shape = x.shape
            # Force trace() to generate a constant by casting to int
            ch = int(x_shape[1])
            if len(x_shape) == 5:
                x = rearrange(x, "n c d h w -> n d h w c")
                x = F.layer_norm(x, [ch])
                x = rearrange(x, "n d h w c -> n c d h w")
            elif len(x_shape) == 4:
                x = rearrange(x, "n c h w -> n h w c")
                x = F.layer_norm(x, [ch])
                x = rearrange(x, "n h w c -> n c h w")
        return x

    def forward(self, x, normalize=True):
        x0 = self.patch_embed(x)
        x0 = self.pos_drop(x0)
        x0_out = self.proj_out(x0, normalize)
        if self.use_v2:
            x0 = self.layers1c[0](x0.contiguous())
        x1 = self.layers1[0](x0.contiguous())
        x1_out = self.proj_out(x1, normalize)
        if self.use_v2:
            x1 = self.layers2c[0](x1.contiguous())
        x2 = self.layers2[0](x1.contiguous())
        x2_out = self.proj_out(x2, normalize)
        if self.use_v2:
            x2 = self.layers3c[0](x2.contiguous())
        x3 = self.layers3[0](x2.contiguous())
        x3_out = self.proj_out(x3, normalize)
        if self.use_v2:
            x3 = self.layers4c[0](x3.contiguous())
        x4 = self.layers4[0](x3.contiguous())
        x4_out = self.proj_out(x4, normalize)
        return [x0_out, x1_out, x2_out, x3_out, x4_out]


# ## Dense Swin Transformer

# In[18]:


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ChannelAttention3D(nn.Module):
    def __init__(self, in_channels, reduction_ratio=2):
        super().__init__()
        reduced_channels = max(in_channels // reduction_ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Conv3d(in_channels, reduced_channels, 1, bias=False),
            QuickGELU(),
            nn.Conv3d(reduced_channels, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention3D(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_descriptor = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(spatial_descriptor))
        return x * attention


# ============== Swin Dense Adapter ==============

class SwinDenseAdapter(nn.Module):
    VALID_MODES = [
        'conv_only', 'channel_only', 'spatial_only',
        'conv_channel', 'conv_spatial', 'channel_spatial',
        'conv_channel_spatial', 'cbam_only', 'conv_cbam',
    ]
    
    def __init__(
        self,
        in_channels:  int,
        conv_dim: int = 16,
        window_size: int = 4,
        dropout_adapter: float = 0.1,
        mode: str = 'conv_only',
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
        use_pre_activation: bool = True,
        use_post_activation: bool = False,
        conv_kernel_size: int = 3,
    ):
        super().__init__()
        
        assert mode in self.VALID_MODES
        
        self.in_channels = in_channels
        self.conv_dim = conv_dim
        self.window = window_size
        self.mode = mode
        self.use_pre_activation = use_pre_activation
        self.use_post_activation = use_post_activation
        
        self.mid_dim = conv_dim * 2
        input_channels = in_channels + self.window * conv_dim
        
        self.bottleneck = nn.Conv3d(input_channels, self.mid_dim, kernel_size=1, bias=True)
        self.bottleneck_act = QuickGELU()
        self.reduce_to_conv = nn.Conv3d(self.mid_dim, conv_dim, kernel_size=1, bias=True)
        
        self._build_transformation_modules(conv_dim, conv_kernel_size, channel_reduction_ratio, spatial_kernel_size)
        
        self.up = nn.Conv3d(conv_dim, in_channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout3d(dropout_adapter)
        
        if use_pre_activation: 
            self.pre_act = QuickGELU()
        if use_post_activation:
            self.post_act = QuickGELU()
        
        self._init_weights()
    
    def _build_transformation_modules(self, conv_dim, conv_kernel_size, channel_reduction_ratio, spatial_kernel_size):
        if self._uses_conv():
            padding = conv_kernel_size // 2
            self.conv3d = nn.Conv3d(conv_dim, conv_dim, kernel_size=conv_kernel_size, padding=padding)
            nn.init.xavier_uniform_(self.conv3d.weight)
            if self.conv3d.bias is not None:
                nn.init.zeros_(self.conv3d.bias)
        else:
            self.conv3d = None
        
        if self._uses_channel_attention():
            self.channel_attn = ChannelAttention3D(conv_dim, reduction_ratio=channel_reduction_ratio)
        else:
            self.channel_attn = None
        
        if self._uses_spatial_attention():
            self.spatial_attn = SpatialAttention3D(kernel_size=spatial_kernel_size)
        else:
            self.spatial_attn = None
    
    def _uses_conv(self):
        return self.mode in ['conv_only', 'conv_channel', 'conv_spatial', 'conv_channel_spatial', 'conv_cbam']
    
    def _uses_channel_attention(self):
        return self.mode in ['channel_only', 'conv_channel', 'channel_spatial', 'conv_channel_spatial', 'cbam_only', 'conv_cbam']
    
    def _uses_spatial_attention(self):
        return self.mode in ['spatial_only', 'conv_spatial', 'channel_spatial', 'conv_channel_spatial', 'cbam_only', 'conv_cbam']
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.bottleneck.weight)
        nn.init.zeros_(self.bottleneck.bias)
        nn.init.xavier_uniform_(self.reduce_to_conv.weight)
        nn.init.zeros_(self.reduce_to_conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    
    def _prepare_prev_adapters(self, x:  torch.Tensor, prev_as:  list) -> torch.Tensor:
        B, C, D, H, W = x.shape
        
        if len(prev_as) == 0:
            return x.new_zeros(B, self.window * self.conv_dim, D, H, W)
        
        use = prev_as[-self.window:] if self.window > 0 else []
        
        if len(use) < self.window:
            pad_n = self.window - len(use)
            pad = [x.new_zeros(B, self.conv_dim, D, H, W)] * pad_n
            use = pad + use
        
        interpolated = []
        for prev in use:
            if prev.shape[2:] != (D, H, W):
                # Detach để tránh gradient flow qua interpolation
                prev = F.interpolate(prev.detach(), size=(D, H, W), mode='trilinear', align_corners=False)
            interpolated.append(prev)
        
        return torch.cat(interpolated, dim=1)
    
    def _apply_transformation(self, x:  torch.Tensor) -> torch.Tensor:
        if self.use_pre_activation and hasattr(self, 'pre_act'):
            x = self.pre_act(x)
        
        if self.mode == 'conv_only': 
            x = self.conv3d(x)
        elif self.mode == 'channel_only':
            x = self.channel_attn(x)
        elif self.mode == 'spatial_only': 
            x = self.spatial_attn(x)
        elif self.mode == 'conv_channel': 
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
        elif self.mode == 'conv_spatial': 
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.spatial_attn(x)
        elif self.mode in ['channel_spatial', 'cbam_only']: 
            x = self.channel_attn(x)
            x = self.spatial_attn(x)
        elif self.mode in ['conv_channel_spatial', 'conv_cbam']:
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
            x = self.spatial_attn(x)
        
        if self.use_post_activation and hasattr(self, 'post_act'):
            x = self.post_act(x)
        
        return x
    
    def forward(self, x:  torch.Tensor, prev_as:  list) -> tuple: 
        B, C, D, H, W = x.shape
        
        prev = self._prepare_prev_adapters(x, prev_as)
        cat = torch.cat([x, prev], dim=1)
        down = self.bottleneck_act(self.bottleneck(cat))
        reduced = self.reduce_to_conv(down)
        
        a_l = self._apply_transformation(reduced)
        a_l = self.dropout(a_l)
        
        up = self.up(a_l)
        
        return a_l, up


# ============== FIX:  Adapted Swin Transformer Block - KHÔNG dùng checkpoint của original block ==============

class AdaptedSwinTransformerBlock(nn.Module):
    """
    Swin Transformer block với Dense Adapter integration
    
    FIX: Disable gradient checkpointing cho original block để tránh conflict
    """
    
    def __init__(
        self,
        original_block: nn.Module,
        embed_dim: int,
        conv_dim: int = 16,
        window:  int = 4,
        dropout_adapter: float = 0.1,
        adapter_mode: str = 'conv_only',
        pre_adapter_mode: str = None,
        post_adapter_mode: str = None,
        channel_reduction_ratio:  int = 2,
        spatial_kernel_size: int = 7,
    ):
        super().__init__()
        
        self.original_block = original_block
        self.embed_dim = embed_dim
        
        self.original_block.use_checkpoint = False
        
        pre_mode = pre_adapter_mode if pre_adapter_mode is not None else adapter_mode
        post_mode = post_adapter_mode if post_adapter_mode is not None else adapter_mode
        
        self.pre_adapter = SwinDenseAdapter(
            in_channels=embed_dim,
            conv_dim=conv_dim,
            window_size=window,
            dropout_adapter=dropout_adapter,
            mode=pre_mode,
            channel_reduction_ratio=channel_reduction_ratio,
            spatial_kernel_size=spatial_kernel_size,
        )
        
        self.post_adapter = SwinDenseAdapter(
            in_channels=embed_dim,
            conv_dim=conv_dim,
            window_size=window,
            dropout_adapter=dropout_adapter,
            mode=post_mode,
            channel_reduction_ratio=channel_reduction_ratio,
            spatial_kernel_size=spatial_kernel_size,
        )
    
    def forward(self, x, mask_matrix, prev_pre:  list, prev_post: list):
        """
        Forward với adapter branches
        
        Args:
            x: Input tensor (B, D, H, W, C) - Swin format
            mask_matrix: Attention mask
            prev_pre:  Previous pre-adapter outputs
            prev_post: Previous post-adapter outputs
        """
        # Convert to (B, C, D, H, W) for adapter
        x_shape = x.shape
        if len(x_shape) == 5: 
            # 3D case:  (B, D, H, W, C)
            x_adapter = rearrange(x, 'b d h w c -> b c d h w')
        else:
            # 2D case: (B, H, W, C)
            x_adapter = rearrange(x, 'b h w c -> b c h w').unsqueeze(2)
        
        # Pre-adapter branch
        a_pre, up_pre = self.pre_adapter(x_adapter, prev_pre)
        
        if len(x_shape) == 5:
            up_pre = rearrange(up_pre, 'b c d h w -> b d h w c')
        else:
            up_pre = rearrange(up_pre.squeeze(2), 'b c h w -> b h w c')
        
        # Original attention path - NO CHECKPOINT
        shortcut = x
        attn_out = self.original_block.forward_part1(x, mask_matrix)
        x = shortcut + self.original_block.drop_path(attn_out) + up_pre
        
        # Post-adapter branch
        if len(x_shape) == 5:
            x_adapter2 = rearrange(x, 'b d h w c -> b c d h w')
        else: 
            x_adapter2 = rearrange(x, 'b h w c -> b c h w').unsqueeze(2)
        
        a_post, up_post = self.post_adapter(x_adapter2, prev_post)
        
        if len(x_shape) == 5:
            up_post = rearrange(up_post, 'b c d h w -> b d h w c')
        else:
            up_post = rearrange(up_post.squeeze(2), 'b c h w -> b h w c')
        
        mlp_out = self.original_block.forward_part2(x)
        x = x + mlp_out + up_post
        
        return x, a_pre, a_post


# ============== Adapted Basic Layer ==============

class AdaptedBasicLayer(nn.Module):
    def __init__(
        self,
        original_layer: nn.Module,
        embed_dim: int,
        conv_dim: int = 16,
        window:  int = 4,
        dropout_adapter: float = 0.1,
        adapter_mode: str = 'conv_only',
        pre_adapter_mode:  str = None,
        post_adapter_mode: str = None,
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
    ):
        super().__init__()
        
        self.window_size = original_layer.window_size
        self.shift_size = original_layer.shift_size
        self.no_shift = original_layer.no_shift
        self.depth = original_layer.depth
        self.use_checkpoint = False  # FIX:  Disable checkpoint at layer level
        self.downsample = original_layer.downsample
        
        self.adapted_blocks = nn.ModuleList()
        for block in original_layer.blocks:
            adapted_block = AdaptedSwinTransformerBlock(
                original_block=block,
                embed_dim=embed_dim,
                conv_dim=conv_dim,
                window=window,
                dropout_adapter=dropout_adapter,
                adapter_mode=adapter_mode,
                pre_adapter_mode=pre_adapter_mode,
                post_adapter_mode=post_adapter_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
            )
            self.adapted_blocks.append(adapted_block)
    
    def forward(self, x, prev_pre_list:  list = None, prev_post_list: list = None):
        if prev_pre_list is None:
            prev_pre_list = []
        if prev_post_list is None:
            prev_post_list = []
        
        x_shape = x.size()
        all_pre = []
        all_post = []
        
        if len(x_shape) == 5:
            b, c, d, h, w = x_shape
            window_size, shift_size = self._get_window_size((d, h, w), self.window_size, self.shift_size)
            x = rearrange(x, "b c d h w -> b d h w c")
            dp = int(np.ceil(d / window_size[0])) * window_size[0]
            hp = int(np.ceil(h / window_size[1])) * window_size[1]
            wp = int(np.ceil(w / window_size[2])) * window_size[2]
            attn_mask = self._compute_mask([dp, hp, wp], window_size, shift_size, x.device)
            
            for adapted_blk in self.adapted_blocks:
                # FIX:  Limit history để giảm memory
                limited_prev_pre = (prev_pre_list + all_pre)[-4:]  # Keep last 4 only
                limited_prev_post = (prev_post_list + all_post)[-4:]
                
                x, a_pre, a_post = adapted_blk(x, attn_mask, limited_prev_pre, limited_prev_post)
                all_pre.append(a_pre)
                all_post.append(a_post)
            
            x = x.view(b, d, h, w, -1)
            if self.downsample is not None:
                x = self.downsample(x)
            x = rearrange(x, "b d h w c -> b c d h w")
        
        elif len(x_shape) == 4:
            b, c, h, w = x_shape
            window_size, shift_size = self._get_window_size((h, w), self.window_size, self.shift_size)
            x = rearrange(x, "b c h w -> b h w c")
            hp = int(np.ceil(h / window_size[0])) * window_size[0]
            wp = int(np.ceil(w / window_size[1])) * window_size[1]
            attn_mask = self._compute_mask([hp, wp], window_size, shift_size, x.device)
            
            for adapted_blk in self.adapted_blocks:
                limited_prev_pre = (prev_pre_list + all_pre)[-4:]
                limited_prev_post = (prev_post_list + all_post)[-4:]
                
                x, a_pre, a_post = adapted_blk(x, attn_mask, limited_prev_pre, limited_prev_post)
                all_pre.append(a_pre)
                all_post.append(a_post)
            
            x = x.view(b, h, w, -1)
            if self.downsample is not None: 
                x = self.downsample(x)
            x = rearrange(x, "b h w c -> b c h w")
        
        # FIX: Detach old adapter outputs để tránh memory accumulation
        all_pre = [p.detach() for p in all_pre[:-1]] + all_pre[-1:]
        all_post = [p.detach() for p in all_post[:-1]] + all_post[-1:]
        
        return x, all_pre, all_post
    
    def _get_window_size(self, x_size, window_size, shift_size=None):
        use_window_size = list(window_size)
        if shift_size is not None:
            use_shift_size = list(shift_size)
        for i in range(len(x_size)):
            if x_size[i] <= window_size[i]:
                use_window_size[i] = x_size[i]
                if shift_size is not None:
                    use_shift_size[i] = 0
        if shift_size is None:
            return tuple(use_window_size)
        else:
            return tuple(use_window_size), tuple(use_shift_size)
    
    def _compute_mask(self, dims, window_size, shift_size, device):
        cnt = 0
        if len(dims) == 3:
            d, h, w = dims
            img_mask = torch.zeros((1, d, h, w, 1), device=device)
            for d_slice in [slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None)]:
                for h_slice in [slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None)]:
                    for w_slice in [slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None)]:
                        img_mask[: , d_slice, h_slice, w_slice, :] = cnt
                        cnt += 1
        elif len(dims) == 2:
            h, w = dims
            img_mask = torch.zeros((1, h, w, 1), device=device)
            for h_slice in [slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None)]:
                for w_slice in [slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None)]:
                    img_mask[:, h_slice, w_slice, :] = cnt
                    cnt += 1
        
        mask_windows = self._window_partition(img_mask, window_size)
        mask_windows = mask_windows.squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask
    
    def _window_partition(self, x, window_size):
        x_shape = x.size()
        if len(x_shape) == 5:
            b, d, h, w, c = x_shape
            x = x.view(b, d // window_size[0], window_size[0], h // window_size[1], window_size[1], w // window_size[2], window_size[2], c)
            windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, window_size[0] * window_size[1] * window_size[2], c)
        else:
            b, h, w, c = x.shape
            x = x.view(b, h // window_size[0], window_size[0], w // window_size[1], window_size[1], c)
            windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0] * window_size[1], c)
        return windows


# ============== Unified Swin Transformer ==============

class UnifiedSwinTransformer(nn.Module):
    def __init__(
        self,
        original_swin: nn.Module,
        conv_dim: int = 16,
        window: int = 4,
        dropout_adapter: float = 0.1,
        adapter_mode: str = 'conv_only',
        pre_adapter_mode: str = None,
        post_adapter_mode: str = None,
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
        freeze_backbone: bool = True,
        pretrain_path: str = None,
    ):
        super().__init__()
        
        # Load pretrained weights first
        if pretrain_path is not None:
            self._load_pretrained_weights(original_swin, pretrain_path)
        
        self.embed_dim = original_swin.embed_dim
        self.num_layers = original_swin.num_layers
        self.patch_norm = original_swin.patch_norm
        self.window_size = original_swin.window_size
        self.patch_size = original_swin.patch_size
        self.use_v2 = original_swin.use_v2
        
        self.patch_embed = original_swin.patch_embed
        self.pos_drop = original_swin.pos_drop
        
        # Create adapted layers
        self.adapted_layers1 = nn.ModuleList()
        self.adapted_layers2 = nn.ModuleList()
        self.adapted_layers3 = nn.ModuleList()
        self.adapted_layers4 = nn.ModuleList()
        
        for layer in original_swin.layers1:
            adapted = AdaptedBasicLayer(
                layer, embed_dim=self.embed_dim,
                conv_dim=conv_dim, window=window,
                dropout_adapter=dropout_adapter,
                adapter_mode=adapter_mode,
                pre_adapter_mode=pre_adapter_mode,
                post_adapter_mode=post_adapter_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
            )
            self.adapted_layers1.append(adapted)
        
        for layer in original_swin.layers2:
            adapted = AdaptedBasicLayer(
                layer, embed_dim=self.embed_dim * 2,
                conv_dim=conv_dim, window=window,
                dropout_adapter=dropout_adapter,
                adapter_mode=adapter_mode,
                pre_adapter_mode=pre_adapter_mode,
                post_adapter_mode=post_adapter_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
            )
            self.adapted_layers2.append(adapted)
        
        for layer in original_swin.layers3:
            adapted = AdaptedBasicLayer(
                layer, embed_dim=self.embed_dim * 4,
                conv_dim=conv_dim, window=window,
                dropout_adapter=dropout_adapter,
                adapter_mode=adapter_mode,
                pre_adapter_mode=pre_adapter_mode,
                post_adapter_mode=post_adapter_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
            )
            self.adapted_layers3.append(adapted)
        
        for layer in original_swin.layers4:
            adapted = AdaptedBasicLayer(
                layer, embed_dim=self.embed_dim * 8,
                conv_dim=conv_dim, window=window,
                dropout_adapter=dropout_adapter,
                adapter_mode=adapter_mode,
                pre_adapter_mode=pre_adapter_mode,
                post_adapter_mode=post_adapter_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
            )
            self.adapted_layers4.append(adapted)
        
        if self.use_v2:
            self.layers1c = original_swin.layers1c
            self.layers2c = original_swin.layers2c
            self.layers3c = original_swin.layers3c
            self.layers4c = original_swin.layers4c
        
        self.num_features = original_swin.num_features
        
        self.adapter_config = {
            'adapter_mode': adapter_mode,
            'pre_adapter_mode': pre_adapter_mode,
            'post_adapter_mode': post_adapter_mode,
            'conv_dim': conv_dim,
            'window': window,
        }
        
        if freeze_backbone: 
            self._freeze_backbone_and_enable_adapters()
    
    def _load_pretrained_weights(self, swin_backbone:  nn.Module, pretrain_path: str):
        print(f"Loading pretrained weights from:  {pretrain_path}")
        
        weight = torch.load(pretrain_path, map_location='cpu')
        
        if 'net' in weight:
            extracted_weight = weight['net']
        elif 'state_dict' in weight: 
            extracted_weight = weight['state_dict']
        else: 
            extracted_weight = weight
        
        store_dict = swin_backbone.state_dict()
        loaded_keys = []
        
        for key in extracted_weight: 
            if "backbone.swinViT" in key: 
                new_key = key.replace("module.backbone.swinViT.", "")
                if new_key in store_dict:
                    store_dict[new_key] = extracted_weight[key]
                    loaded_keys.append(new_key)
            elif key in store_dict: 
                store_dict[key] = extracted_weight[key]
                loaded_keys.append(key)
        
        swin_backbone.load_state_dict(store_dict, strict=False)
        print(f"Successfully loaded {len(loaded_keys)} pretrained weight tensors!")
    
    def _freeze_backbone_and_enable_adapters(self):
        print("Freezing Swin Transformer backbone...")
        
        trainable_params = 0
        frozen_params = 0
        
        adapter_keywords = [
            'pre_adapter', 'post_adapter',
            'bottleneck', 'reduce_to_conv', 'up',
            'conv3d', 'channel_attn', 'spatial_attn',
            'pre_act', 'post_act'
        ]
        
        for name, param in self.named_parameters():
            param.requires_grad = False
            frozen_params += param.numel()
        
        for name, param in self.named_parameters():
            is_adapter = any(keyword in name for keyword in adapter_keywords)
            is_in_adapted_layer = 'adapted_' in name
            
            if is_adapter and is_in_adapted_layer: 
                param.requires_grad = True
                trainable_params += param.numel()
                frozen_params -= param.numel()
        
        print(f"\n{'='*60}")
        print(f"Trainable parameters: {trainable_params: ,} ({trainable_params/1e6:.2f}M)")
        print(f"Frozen parameters: {frozen_params:,} ({frozen_params/1e6:.2f}M)")
        print(f"Trainable ratio: {100*trainable_params/(trainable_params+frozen_params):.2f}%")
        print(f"{'='*60}\n")
    
    def proj_out(self, x, normalize=False):
        if normalize:
            x_shape = x.shape
            ch = int(x_shape[1])
            if len(x_shape) == 5:
                x = rearrange(x, "n c d h w -> n d h w c")
                x = F.layer_norm(x, [ch])
                x = rearrange(x, "n d h w c -> n c d h w")
            elif len(x_shape) == 4:
                x = rearrange(x, "n c h w -> n h w c")
                x = F.layer_norm(x, [ch])
                x = rearrange(x, "n h w c -> n c h w")
        return x
    
    def forward(self, x, normalize=True):
        x0 = self.patch_embed(x)
        x0 = self.pos_drop(x0)
        x0_out = self.proj_out(x0, normalize)
        
        # Mỗi stage bắt đầu với empty history
        
        # Stage 1
        if self.use_v2:
            x0 = self.layers1c[0](x0.contiguous())
        x1, _, _ = self.adapted_layers1[0](x0.contiguous(), [], [])
        x1_out = self.proj_out(x1, normalize)
        
        # Stage 2
        if self.use_v2:
            x1 = self.layers2c[0](x1.contiguous())
        x2, _, _ = self.adapted_layers2[0](x1.contiguous(), [], [])
        x2_out = self.proj_out(x2, normalize)
        
        # Stage 3
        if self.use_v2:
            x2 = self.layers3c[0](x2.contiguous())
        x3, _, _ = self.adapted_layers3[0](x2.contiguous(), [], [])
        x3_out = self.proj_out(x3, normalize)
        
        # Stage 4
        if self.use_v2:
            x3 = self.layers4c[0](x3.contiguous())
        x4, _, _ = self.adapted_layers4[0](x3.contiguous(), [], [])
        x4_out = self.proj_out(x4, normalize)
        
        return [x0_out, x1_out, x2_out, x3_out, x4_out]
    
    def get_adapter_stats(self) -> dict:
        total_params = 0
        adapter_params = 0
        
        for name, param in self.named_parameters():
            total_params += param.numel()
            if 'adapted_' in name and any(kw in name for kw in ['pre_adapter', 'post_adapter']):
                adapter_params += param.numel()
        
        return {
            'total_params':  total_params,
            'adapter_params': adapter_params,
            'adapter_ratio': adapter_params / total_params if total_params > 0 else 0,
            'config': self.adapter_config,
        }


# ============== Classification Model ==============

class UnifiedSwinClassificationModel(nn.Module):
    def __init__(
        self,
        swin_backbone: nn.Module,
        num_classes: int = 5,
        conv_dim: int = 16,
        window: int = 4,
        dropout_adapter: float = 0.1,
        adapter_mode: str = 'conv_only',
        pre_adapter_mode: str = None,
        post_adapter_mode: str = None,
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
        freeze_backbone: bool = True,
        pretrain_path:  str = None,
        pool:  str = 'mean',
    ):
        super().__init__()
        
        self.backbone = UnifiedSwinTransformer(
            original_swin=swin_backbone,
            conv_dim=conv_dim,
            window=window,
            dropout_adapter=dropout_adapter,
            adapter_mode=adapter_mode,
            pre_adapter_mode=pre_adapter_mode,
            post_adapter_mode=post_adapter_mode,
            channel_reduction_ratio=channel_reduction_ratio,
            spatial_kernel_size=spatial_kernel_size,
            freeze_backbone=freeze_backbone,
            pretrain_path=pretrain_path,
        )
        
        self.pool = pool
        self.pooling = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        final_dim = 768 # swin_backbone.num_features
        self.fc = nn.Linear(final_dim, num_classes)
        
        self.freeze_backbone = freeze_backbone
        self._init_head_weights()
        
        if freeze_backbone:
            for param in self.fc.parameters():
                param.requires_grad = True
    
    def _init_head_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        print("Initialize classification head successfully!")
    
    def forward(self, x):
        features = self.backbone(x)
        x = features[-1]
        x = self.pooling(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
    
    def train(self, mode=True):
        if mode:
            super().train(mode)
            if self.freeze_backbone:
                self.backbone.patch_embed.eval()
                self.backbone.pos_drop.eval()
                
                for adapted_layer in [
                    self.backbone.adapted_layers1,
                    self.backbone.adapted_layers2,
                    self.backbone.adapted_layers3,
                    self.backbone.adapted_layers4,
                ]: 
                    for layer in adapted_layer: 
                        for adapted_blk in layer.adapted_blocks: 
                            adapted_blk.pre_adapter.train()
                            adapted_blk.post_adapter.train()
                            adapted_blk.original_block.eval()
                
                self.fc.train()
        else:
            super().train(False)
    
    def get_model_summary(self) -> dict:
        adapter_stats = self.backbone.get_adapter_stats()
        return {
            'model_config': {
                'embed_dim': self.backbone.embed_dim,
                'num_layers': self.backbone.num_layers,
                'freeze_backbone': self.freeze_backbone,
            },
            'adapter_stats': adapter_stats,
        }


# ============== Ablation Configs ==============

def create_ablation_configs() -> list:
    modes = SwinDenseAdapter.VALID_MODES
    configs = []
    
    for mode in modes: 
        configs.append({
            'name':  f'{mode}',
            'adapter_mode': mode,
            'pre_adapter_mode': None,
            'post_adapter_mode':  None,
        })
    
    interesting_combos = [
        ('conv_only', 'channel_spatial'),
        ('channel_only', 'spatial_only'),
        ('conv_channel', 'conv_spatial'),
        ('conv_only', 'conv_cbam'),
    ]
    
    for pre_mode, post_mode in interesting_combos: 
        configs.append({
            'name': f'asymm_pre_{pre_mode}_post_{post_mode}',
            'adapter_mode': 'conv_only',
            'pre_adapter_mode': pre_mode,
            'post_adapter_mode': post_mode,
        })
    
    return configs


def run_ablation_study(ablation_id=0):
    configs = create_ablation_configs()
    print("Available Ablation Configurations:")
    print("=" * 60)
    for i, config in enumerate(configs):
        print(f"{i}.{config['name']}")
    print("=" * 60)
    return configs[ablation_id]


# In[19]:


def create_swin_backbone():
    """
    Create the original Swin Transformer backbone
    Điều chỉnh parameters theo configuration bạn đang sử dụng
    """
    # Nếu dùng MONAI
    # from monai.networks.nets.swin_unetr import SwinTransformer
    
    swin_backbone = SwinTransformer(
        in_chans=1,  # MRI thường là single channel, đổi thành 3 nếu dùng RGB
        embed_dim=48,  # Base embedding dimension
        window_size=(7, 7, 7),  # Window size cho 3D
        patch_size=(2, 2, 2),  # Patch size
        depths=(2, 2, 6, 2),  # Số blocks mỗi stage
        num_heads=(3, 6, 12, 24),  # Số attention heads mỗi stage
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        spatial_dims=3,
        use_v2=False,  # Set True nếu dùng SwinUNETR v2
    )
    
    return swin_backbone


# ============== Main Model Creation Function ==============

def create_unified_swin_model(config, pretrain_path=None):
    """
    Create Unified Swin Classification Model with adapters
    
    Args:
        config:  Ablation configuration dict
        pretrain_path:  Path to pretrained weights (e.g., SupRem)
    """
    print(f"\nCreating Swin model with config: {config['name']}")
    
    # Create backbone (weights will be loaded inside UnifiedSwinClassificationModel)
    swin_backbone = create_swin_backbone()
    
    # Create classification model with adapters
    # Pretrained loading happens automatically inside
    model = UnifiedSwinClassificationModel(
        swin_backbone=swin_backbone,
        num_classes=5,
        # Adapter configuration
        conv_dim=8,
        window=2,
        dropout_adapter=0.3,
        adapter_mode=config['adapter_mode'],
        pre_adapter_mode=config.get('pre_adapter_mode'),
        post_adapter_mode=config.get('post_adapter_mode'),
        channel_reduction_ratio=2,
        spatial_kernel_size=7,
        freeze_backbone=True,
        pretrain_path=pretrain_path,  # <-- TRUYỀN PRETRAIN PATH VÀO ĐÂY
        pool='mean',
    )
    
    # Print model summary
    summary = model.get_model_summary()
    print(f"\nModel Summary:")
    print(f"  Adapter Config: {summary['adapter_stats']['config']}")
    print(f"  Total Params: {summary['adapter_stats']['total_params']: ,}")
    print(f"  Adapter Params: {summary['adapter_stats']['adapter_params']:,}")
    print(f"  Adapter Ratio: {summary['adapter_stats']['adapter_ratio']:.2%}")
    
    return model


# ======================================================================================
# ==== HẾT PHẦN COPY. Dưới đây là build_model() cho khung baseline chung ================
# ======================================================================================

# đường dẫn pretrained SwinUNETR SuPreM mà notebook dùng (KHÔNG phải vit in21k)
_DEFAULT_SUPREM_PATH = "/network-volume/hieupt-data/pretrained/supervised_suprem_swinunetr_2100.pth"

# ablation_id=11 trong notebook: interesting_combos[2] = ('conv_channel', 'conv_spatial')
_DEFAULT_ADAPTER_MODE = "conv_only"
_DEFAULT_PRE_ADAPTER_MODE = "conv_channel"
_DEFAULT_POST_ADAPTER_MODE = "conv_spatial"


def build_model(cfg):
    """Dựng UnifiedSwinClassificationModel (Swin đóng băng + Dense-Adapter).

    - num_classes  <- cfg.num_classes
    - pretrain_path: cfg.model_kwargs['pretrain_path'] nếu có, else _DEFAULT_SUPREM_PATH;
      truyền None (hoặc key có giá trị None) để bỏ nạp pretrained (smoke test / thiếu weight).
    - hyperparam adapter đọc từ cfg.model_kwargs (default = giá trị notebook ablation_id=11).
    """
    mk = cfg.model_kwargs or {}

    # pretrain_path: cho phép override; nếu không truyền key thì dùng default SuPreM.
    if "pretrain_path" in mk:
        pretrain_path = mk["pretrain_path"]
    elif getattr(cfg, "pretrained_path", None) and "suprem" in str(cfg.pretrained_path).lower():
        pretrain_path = cfg.pretrained_path
    else:
        pretrain_path = _DEFAULT_SUPREM_PATH

    swin_backbone = create_swin_backbone()

    model = UnifiedSwinClassificationModel(
        swin_backbone=swin_backbone,
        num_classes=cfg.num_classes,
        conv_dim=mk.get("conv_dim", 8),
        window=mk.get("window", 2),
        dropout_adapter=mk.get("dropout_adapter", 0.3),
        adapter_mode=mk.get("adapter_mode", _DEFAULT_ADAPTER_MODE),
        pre_adapter_mode=mk.get("pre_adapter_mode", _DEFAULT_PRE_ADAPTER_MODE),
        post_adapter_mode=mk.get("post_adapter_mode", _DEFAULT_POST_ADAPTER_MODE),
        channel_reduction_ratio=mk.get("channel_reduction_ratio", 2),
        spatial_kernel_size=mk.get("spatial_kernel_size", 7),
        freeze_backbone=mk.get("freeze_backbone", True),
        pretrain_path=pretrain_path,
        pool=mk.get("pool", "mean"),
    )
    return model
