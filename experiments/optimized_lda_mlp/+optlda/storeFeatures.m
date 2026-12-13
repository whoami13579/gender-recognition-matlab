function X = storeFeatures(store, prep)
%STOREFEATURES Return (and cache) preprocessed features for a variant.
key = jsonencode(prep);
if ~isKey(store.Cache, key)
    store.Cache(key) = optlda.preprocess(store.Images, prep);
end
X = store.Cache(key);
end
