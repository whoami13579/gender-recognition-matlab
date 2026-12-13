function store = featureStore(images)
%FEATURESTORE Lazy cache of per-image preprocessing variants for one dataset.
%   Preprocessing fits no statistics (each output depends on one image), so
%   computing a variant once for every training image cannot leak labels or
%   validation information. Data-dependent steps (pixel scaling, LDA, MLP)
%   are always fitted inside each training partition.
store = struct('Images', {images(:)}, 'Cache', containers.Map('KeyType', 'char', 'ValueType', 'any'));
end
