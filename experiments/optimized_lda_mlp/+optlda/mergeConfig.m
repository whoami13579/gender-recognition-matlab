function config = mergeConfig(config, override)
%MERGECONFIG Apply a partial override recursively, rejecting unknown fields.
if ~isstruct(override) || ~isscalar(override)
    error('optlda:InvalidConfig', 'Overrides must be scalar structs.');
end
for name = string(fieldnames(override)).'
    if ~isfield(config, name)
        error('optlda:InvalidConfig', 'Unknown option "%s".', name);
    end
    value = override.(name);
    if isstruct(value) && isstruct(config.(name))
        config.(name) = optlda.mergeConfig(config.(name), value);
    else
        config.(name) = value;
    end
end
end
