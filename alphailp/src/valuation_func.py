import torch
import torch.nn as nn
from neural_utils import MLP, LogisticRegression


################################
# Valuation functions for YOLO #
################################

class YOLOColorValuationFunction(nn.Module):
    """The function v_color.
    """

    def __init__(self):
        super(YOLOColorValuationFunction, self).__init__()

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor B * d of object-centric representation.
                [x1, y1, x2, y2, color1, color2, color3,
                    shape1, shape2, shape3, objectness]
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_color = z[:, 4:7]
        return (a * z_color).sum(dim=1)


class YOLOShapeValuationFunction(nn.Module):
    """The function v_shape.
    """

    def __init__(self):
        super(YOLOShapeValuationFunction, self).__init__()

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
                [x1, y1, x2, y2, color1, color2, color3,
                    shape1, shape2, shape3, objectness]
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_shape = z[:, 7:10]
        # a_batch = a.repeat((z.size(0), 1))  # one-hot encoding for batch
        return (a * z_shape).sum(dim=1)


class YOLOInValuationFunction(nn.Module):
    """The function v_in.
    """

    def __init__(self):
        super(YOLOInValuationFunction, self).__init__()

    def forward(self, z, x):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
                [x1, y1, x2, y2, color1, color2, color3,
                    shape1, shape2, shape3, objectness]
            x (none): A dummy argment to represent the input constant.

        Returns:
            A batch of probabilities.
        """
        return z[:, -1]


class YOLOClosebyValuationFunction(nn.Module):
    """The function v_closeby.
    """

    def __init__(self, device):
        super(YOLOClosebyValuationFunction, self).__init__()
        self.device = device
        self.mlp = MLP(input_size=22, hidden_size=50, output_size=1)

    def forward(self, z1, z2):
        """
        Args:
            z1 (tensor): 2-d tensor (B * D), the object-centric representation.
            z2 (tensor): 2-d tensor (B * D), the object-centric representation.

        Returns:
            A batch of probabilities.
        """
        z = torch.cat((z1, z2), dim=1)
        return torch.sigmoid(self.mlp(z)).squeeze()


class YOLOOnlineValuationFunction(nn.Module):
    """The function v_online.
    """

    def __init__(self, device):
        super(YOLOOnlineValuationFunction, self).__init__()
        self.device = device
        self.mlp = MLP(input_size=22, hidden_size=50, output_size=1)

    def forward(self, z1, z2):
        """
        Args:
            z1 (tensor): 2-d tensor (B * D), the object-centric representation.
            z2 (tensor): 2-d tensor (B * D), the object-centric representation.

        Returns:
            A batch of probabilities.
        """
        z = torch.cat((z1, z2), dim=1)
        x = z[:, 0]  # x1
        y = z[:, 1]  # y1
        x_ = z[:, 11]  # x2
        y_ = z[:, 12]  # y2
        return torch.sigmoid(self.mlp(z)).squeeze()


################################
# Valuation functions for Slot Attention #
################################

class SlotAttentionInValuationFunction(nn.Module):
    """The function v_in.
    """

    def __init__(self, device):
        super(SlotAttentionInValuationFunction, self).__init__()
        self.device = device

    def forward(self, z, x):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
            x (none): A dummy argment to represent the input constant.

        Returns:
            A batch of probabilities.
        """
        return z[:, -1]


class SlotAttentionColorValuationFunction(nn.Module):
    """The function v_color.
    """

    def __init__(self, device):
        super(SlotAttentionColorValuationFunction, self).__init__()
        self.device = device

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_color = z[:, 0:8]
        return (a * z_color).sum(dim=1)


class SlotAttentionShapeValuationFunction(nn.Module):
    """The function v_shape.
    """

    def __init__(self, device):
        super(SlotAttentionShapeValuationFunction, self).__init__()
        self.device = device

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_shape = z[:, 8:11]
        return (a * z_shape).sum(dim=1)


class SlotAttentionSizeValuationFunction(nn.Module):
    """The function v_size.
    """

    def __init__(self, device):
        super(SlotAttentionSizeValuationFunction, self).__init__()
        self.device = device

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_size = z[:, 11:13]
        return (a * z_size).sum(dim=1)


class SlotAttentionMaterialValuationFunction(nn.Module):
    """The function v_material.
    """

    def __init__(self, device):
        super(SlotAttentionMaterialValuationFunction, self).__init__()
        self.device = device

    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * D), the object-centric representation.
            a (tensor): The one-hot tensor that is expanded to the batch size.

        Returns:
            A batch of probabilities.
        """
        z_material = z[:, 13:15]
        return (a * z_material).sum(dim=1)


class SlotAttentionRightSideValuationFunction(nn.Module):
    """The function v_rightside.
    """

    def __init__(self, device):
        super(SlotAttentionRightSideValuationFunction, self).__init__()
        self.device = device
        self.mlp = MLP(input_size=38, hidden_size=50, output_size=1)

    def forward(self, z1, z2):
        """
        Args:
            z1 (tensor): 2-d tensor (B * D), the object-centric representation.
            z2 (tensor): 2-d tensor (B * D), the object-centric representation.

        Returns:
            A batch of probabilities.
        """
        z = torch.cat((z1, z2), dim=1)
        x1 = z[:, 15]
        x2 = z[:, 34]
        objectness1 = z[:, 18]
        objectness2 = z[:, 37]
        prob = torch.sigmoid(self.mlp(z)).squeeze()
        return prob * objectness1 * objectness2


class SlotAttentionLeftSideValuationFunction(nn.Module):
    """The function v_leftside.
    """

    def __init__(self, device):
        super(SlotAttentionLeftSideValuationFunction, self).__init__()
        self.device = device
        self.mlp = MLP(input_size=38, hidden_size=50, output_size=1)

    def forward(self, z1, z2):
        """
        Args:
            z1 (tensor): 2-d tensor (B * D), the object-centric representation.
            z2 (tensor): 2-d tensor (B * D), the object-centric representation.

        Returns:
            A batch of probabilities.
        """
        z = torch.cat((z1, z2), dim=1)
        x1 = z[:, 15]
        x2 = z[:, 34]
        objectness1 = z[:, 18]
        objectness2 = z[:, 37]
        prob = torch.sigmoid(self.mlp(z)).squeeze()
        return prob * objectness1 * objectness2


class SlotAttentionFrontValuationFunction(nn.Module):
    """The function v_front.
    """

    def __init__(self, device):
        super(SlotAttentionFrontValuationFunction, self).__init__()
        self.device = device
        self.mlp = MLP(input_size=38, hidden_size=50, output_size=1)

    def forward(self, z1, z2):
        """
        Args:
            z1 (tensor): 2-d tensor (B * D), the object-centric representation.
            z2 (tensor): 2-d tensor (B * D), the object-centric representation.

        Returns:
            A batch of probabilities.
        """
        z = torch.cat((z1, z2), dim=1)
        z1 = z[:, 15]
        z2 = z[:, 34]
        objectness1 = z[:, 18]
        objectness2 = z[:, 37]
        prob = torch.sigmoid(self.mlp(z)).squeeze()
        return prob * objectness1 * objectness2


################################
# Valuation functions for MNIST MI-PLL #
################################

class MNISTDigitValueValuationFunction(nn.Module):
    """
    CP: Classifier Predicate - Neural network for digit classification
    Maps: digit_value(instance, digit) = probability that instance is digit
    
    This is the CP neural predicate that classifies MNIST digits (0-9).
    """
    
    def __init__(self, device, feature_dim=11):
        super(MNISTDigitValueValuationFunction, self).__init__()
        self.device = device
        self.feature_dim = feature_dim
        
        # MLP that takes object features and outputs digit probabilities
        # Input: object features [B, feature_dim]
        # Output: digit logits [B, 10]
        self.mlp = MLP(
            in_channels=feature_dim,
            out_channels=10,  # 10 digits (0-9)
            hidden_dim=64
        )
    
    def forward(self, z, a):
        """
        Args:
            z (tensor): 2-d tensor (B * feature_dim), object-centric representation
                from perception module
            a (tensor): One-hot encoding (B * 10) for the target digit
        
        Returns:
            A batch of probabilities [B] - probability that z represents digit a
        """
        # Get digit probabilities from features
        # MLP already applies sigmoid, but we want softmax for classification
        # So we'll use the raw logits before sigmoid
        # Actually, MLP applies sigmoid, so we need to get logits differently
        # Let's create a separate path for logits
        x = self.mlp.layer_1(z)
        x = self.mlp.relu(x)
        x = self.mlp.layer_2(x)
        x = self.mlp.relu(x)
        logits = self.mlp.layer_out(x)  # [B, 10] - raw logits
        
        # Convert to probabilities
        probs = torch.softmax(logits, dim=1)  # [B, 10]
        
        # Return probability for the target digit
        # a is one-hot [B, 10], so (a * probs).sum(dim=1) gives probability for target digit
        return (a * probs).sum(dim=1)  # [B]
