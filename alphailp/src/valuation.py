import torch
import torch.nn as nn
import torch.nn.functional as F
from valuation_func import *


class YOLOValuationModule(nn.Module):
    """A module to call valuation functions.
        Attrs:
            lang (language): The language.
            device (device): The device.
            layers (list(nn.Module)): The list of valuation functions.
            vfs (dic(str->nn.Module)): The dictionaty that maps a predicate name to the corresponding valuation function.
            attrs (dic(term->tensor)): The dictionary that maps an attribute term to the corresponding one-hot encoding.
            dataset (str): The dataset.
    """

    def __init__(self, lang, device, dataset):
        super().__init__()
        self.lang = lang
        self.device = device
        self.layers, self.vfs = self.init_valuation_functions(device, dataset)
        # attr_term -> vector representation dic
        self.attrs = self.init_attr_encodings(device)
        self.dataset = dataset

    def init_valuation_functions(self, device, dataset=None):
        """
            Args:
                device (device): The device.
                dataset (str): The dataset.

            Retunrs:
                layers (list(nn.Module)): The list of valuation functions.
                vfs (dic(str->nn.Module)): The dictionaty that maps a predicate name to the corresponding valuation function.
        """
        layers = []
        vfs = {}  # a dictionary: pred_name -> valuation function
        v_color = YOLOColorValuationFunction()
        vfs['color'] = v_color
        layers.append(v_color)
        v_shape = YOLOShapeValuationFunction()
        vfs['shape'] = v_shape
        v_in = YOLOInValuationFunction()
        vfs['in'] = v_in
        layers.append(v_in)
        v_closeby = YOLOClosebyValuationFunction(device)
        #if dataset in ['closeby', 'red-triangle']:
        vfs['closeby'] = v_closeby
        vfs['closeby'].load_state_dict(torch.load(
                'src/weights/neural_predicates/closeby_pretrain.pt', map_location=device))
        vfs['closeby'].eval()
        layers.append(v_closeby)
            #print('Pretrained  neural predicate closeby have been loaded!')
        #elif dataset == 'online-pair':
        v_online = YOLOOnlineValuationFunction(device)
        vfs['online'] = v_online
        vfs['online'].load_state_dict(torch.load(
                'src/weights/neural_predicates/online_pretrain.pt', map_location=device))
        vfs['online'].eval()
        layers.append(v_online)
        #    print('Pretrained  neural predicate online have been loaded!')
        return nn.ModuleList(layers), vfs

    def init_attr_encodings(self, device):
        """Encode color and shape into one-hot encoding.

            Args:
                device (device): The device.

            Returns:
                attrs (dic(term->tensor)): The dictionary that maps an attribute term to the corresponding one-hot encoding.
        """
        attr_names = ['color', 'shape']
        attrs = {}
        for dtype_name in attr_names:
            for term in self.lang.get_by_dtype_name(dtype_name):
                term_index = self.lang.term_index(term)
                num_classes = len(self.lang.get_by_dtype_name(dtype_name))
                one_hot = F.one_hot(torch.tensor(
                    term_index).to(device), num_classes=num_classes)
                one_hot.to(device)
                attrs[term] = one_hot
        return attrs

    def forward(self, zs, atom):
        """Convert the object-centric representation to a valuation tensor.

            Args:
                zs (tensor): The object-centric representaion (the output of the YOLO model).
                atom (atom): The target atom to compute its proability.

            Returns:
                A batch of the probabilities of the target atom.
        """
        if atom.pred.name in self.vfs:
            args = [self.ground_to_tensor(term, zs) for term in atom.terms]
            # call valuation function
            return self.vfs[atom.pred.name](*args)
        else:
            return torch.zeros((zs.size(0), )).to(
                torch.float32).to(self.device)

    def ground_to_tensor(self, term, zs):
        """Ground terms into tensor representations.

            Args:
                term (term): The term to be grounded.
                zs (tensor): The object-centric representation.

            Return:
                The tensor representation of the input term.
        """
        term_index = self.lang.term_index(term)
        if term.dtype.name == 'object':
            return zs[:, term_index]
        elif term.dtype.name == 'color' or term.dtype.name == 'shape':
            return self.attrs[term]
        elif term.dtype.name == 'image':
            return None
        else:
            assert 0, "Invalid datatype of the given term: " + \
                str(term) + ':' + term.dtype.name


class SlotAttentionValuationModule(nn.Module):
    """A module to call valuation functions.
        Attrs:
            lang (language): The language.
            device (device): The device.
            layers (list(nn.Module)): The list of valuation functions.
            vfs (dic(str->nn.Module)): The dictionaty that maps a predicate name to the corresponding valuation function.
            attrs (dic(term->tensor)): The dictionary that maps an attribute term to the corresponding one-hot encoding.
            dataset (str): The dataset.
    """

    def __init__(self, lang, device, pretrained=True):
        super().__init__()
        self.lang = lang
        self.device = device
        self.colors = ["cyan", "blue", "yellow",
                       "purple", "red", "green", "gray", "brown"]
        self.shapes = ["sphere", "cube", "cylinder"]
        self.sizes = ["large", "small"]
        self.materials = ["rubber", "metal"]
        self.sides = ["left", "right"]

        self.layers, self.vfs = self.init_valuation_functions(
            device, pretrained)

    def init_valuation_functions(self, device, pretrained):
        """
            Args:
                device (device): The device.
                pretrained (bool): The flag if the neural predicates are pretrained or not.

            Retunrs:
                layers (list(nn.Module)): The list of valuation functions.
                vfs (dic(str->nn.Module)): The dictionaty that maps a predicate name to the corresponding valuation function.
        """
        layers = []
        vfs = {}  # pred name -> valuation function
        v_color = SlotAttentionColorValuationFunction(device)
        vfs['color'] = v_color
        v_shape = SlotAttentionShapeValuationFunction(device)
        vfs['shape'] = v_shape
        v_in = SlotAttentionInValuationFunction(device)
        vfs['in'] = v_in
        v_size = SlotAttentionSizeValuationFunction(device)
        vfs['size'] = v_size
        v_material = SlotAttentionMaterialValuationFunction(device)
        vfs['material'] = v_material
        v_rightside = SlotAttentionRightSideValuationFunction(device)
        vfs['rightside'] = v_rightside
        v_leftside = SlotAttentionLeftSideValuationFunction(device)
        vfs['leftside'] = v_leftside
        v_front = SlotAttentionFrontValuationFunction(device)
        vfs['front'] = v_front
        if pretrained:
            v_rightside.load_state_dict(torch.load(
                'src/weights/neural_predicates/rightside_pretrain.pt', map_location=device))
            v_rightside.eval()
            v_leftside.load_state_dict(torch.load(
                'src/weights/neural_predicates/leftside_pretrain.pt', map_location=device))
            v_leftside.eval()
            v_front.load_state_dict(torch.load(
                'src/weights/neural_predicates/front_pretrain.pt', map_location=device))
            v_front.eval()

        return nn.ModuleList([v_color, v_shape, v_in, v_size, v_material, v_rightside, v_leftside, v_front]), vfs

    def forward(self, zs, atom):
        """Convert the object-centric representation to a valuation tensor.

            Args:
                zs (tensor): The object-centric representaion (the output of the YOLO model).
                atom (atom): The target atom to compute its proability.

            Returns:
                A batch of the probabilities of the target atom.
        """
        # term: logical term
        # arg: vector representation of the term
        # zs = self.preprocess(zs)
        args = [self.ground_to_tensor(term, zs) for term in atom.terms]
        # call valuation function
        return self.vfs[atom.pred.name](*args)

    def ground_to_tensor(self, term, zs):
        """Ground terms into tensor representations.

            Args:
                term (term): The term to be grounded.
                zs (tensor): The object-centric representation.
        """
        term_index = self.lang.term_index(term)
        if term.dtype.name == 'object':
            return zs[:, term_index]
        elif term.dtype.name == 'image':
            return None
        else:
            # other attributes
            return self.term_to_onehot(term, batch_size=zs.size(0))

    def term_to_onehot(self, term, batch_size):
        """
            Args:
                term (term): The term to be converted.
                batch_size (int): The batch size.

            Returns:
                The one-hot tensor representation of the term.
        """
        term_index = self.lang.term_index(term)
        num_classes = len(self.lang.get_by_dtype_name(term.dtype.name))
        one_hot = F.one_hot(torch.tensor(
            term_index).to(self.device), num_classes=num_classes)
        one_hot = one_hot.unsqueeze(0).repeat((batch_size, 1))
        return one_hot


class MIPLLValuationModule(nn.Module):
    """
    Valuation Module for MNIST MI-PLL with TP/CP/OP Semantics
    
    Maps:
    - CP: digit_value(instance, digit) - Neural predicate (CNN for digit classification)
    - TP: transition(digit, digit, label) - Logical function (handled by clauses)
    - OP: op(bag, label) - Background knowledge (handled by FactsConverter)
    """
    
    def __init__(self, lang, device, dataset='add', feature_dim=11):
        super().__init__()
        self.lang = lang
        self.device = device
        self.dataset = dataset
        self.feature_dim = feature_dim
        
        # CP: Neural predicate for digit classification
        self.digit_value_vf = MNISTDigitValueValuationFunction(device, feature_dim)
        
        # Store valuation functions
        self.vfs = {
            'digit_value': self.digit_value_vf,
        }
        
        # Initialize digit one-hot encodings
        self.digit_attrs = self.init_digit_encodings(device)
    
    def init_digit_encodings(self, device):
        """Encode digits (0-9) into one-hot encoding.
        
        Args:
            device (device): The device.
        
        Returns:
            attrs (dic(term->tensor)): Dictionary mapping digit terms to one-hot encodings.
        """
        attrs = {}
        for term in self.lang.get_by_dtype_name('digit'):
            term_index = self.lang.term_index(term)
            num_classes = len(self.lang.get_by_dtype_name('digit'))
            one_hot = F.one_hot(torch.tensor(term_index).to(device), num_classes=num_classes)
            attrs[term] = one_hot
        return attrs
    
    def forward(self, zs, atom):
        """Convert the object-centric representation to a valuation tensor.
        
        Args:
            zs (tensor): Object-centric representation [B, e, d] from perception module
            atom (atom): Target atom to compute probability
        
        Returns:
            A batch of probabilities [B]
        """
        if atom.pred.name in self.vfs:
            args = [self.ground_to_tensor(term, zs) for term in atom.terms]
            return self.vfs[atom.pred.name](*args)
        else:
            # For non-neural predicates (e.g., transition, in_bag), return zeros
            # They are handled by logical clauses, not neural networks
            batch_size = zs.size(0)
            return torch.zeros(batch_size, dtype=torch.float32, device=self.device)
    
    def ground_to_tensor(self, term, zs):
        """Ground terms into tensor representations.
        
        Args:
            term (term): Logical term to be grounded
            zs (tensor): Object-centric representation [B, e, d]
        
        Returns:
            Tensor representation of the term
        """
        if term.dtype.name == 'instance':
            # Map instance to object index in zs
            term_index = self.lang.term_index(term)
            return zs[:, term_index]  # [B, d]
        
        elif term.dtype.name == 'digit':
            # Return one-hot encoding for digit
            batch_size = zs.size(0)
            one_hot = self.digit_attrs[term]  # [10]
            return one_hot.unsqueeze(0).repeat(batch_size, 1)  # [B, 10]
        
        else:
            # For other types (bag, label), return None or handle appropriately
            return None
    
    def get_params(self):
        """Return trainable parameters (CP neural predicate)"""
        return list(self.digit_value_vf.parameters())
