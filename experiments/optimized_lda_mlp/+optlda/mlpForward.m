function [logits, inputs, pre] = mlpForward(Z, W, b, activation)
%MLPFORWARD Logits of a fully connected network with one hidden activation.
%   INPUTS{l} is the input to layer l; PRE{l} the pre-activation of hidden l.
L = numel(W);
inputs = cell(1, L);
pre = cell(1, max(L - 1, 0));
a = Z;
for l = 1:L
    inputs{l} = a;
    z = a * W{l} + b{l};
    if l < L
        pre{l} = z;
        switch activation
            case "tanh"
                a = tanh(z);
            case "sigmoid"
                a = 1 ./ (1 + exp(-z));
            case "relu"
                a = max(z, 0);
            case "leakyrelu"
                a = max(z, 0.01 * z);
            otherwise
                error('optlda:InvalidConfig', 'Unknown activation "%s".', activation);
        end
    end
end
logits = z;
if any(~isfinite(logits))
    error('optlda:NumericalRange', 'MLP logits are not finite.');
end
end
