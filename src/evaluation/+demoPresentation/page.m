function p = page(name, shape, draw, note, data)
%PAGE Describe a chart or table independently of its graphical container.
arguments
    name (1,1) string
    shape (1,2) double = [0 0]
    draw = []
    note = ""
    data table = table()
end
p = struct('Name', name, 'ExportTitle', name, 'Shape', shape, 'Draw', draw, ...
    'Note', string(note), 'Table', data);
end
