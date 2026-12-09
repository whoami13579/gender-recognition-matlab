function yes = resultPathsOverlap(a, b)
% Both paths must already be absolute and normalized.
a = strip(string(a), 'right', filesep) + filesep;
b = strip(string(b), 'right', filesep) + filesep;
yes = startsWith(a, b, 'IgnoreCase', ispc) || startsWith(b, a, 'IgnoreCase', ispc);
end
