// Package the game for offline sharing without committing a second copy.
const fs = require('node:fs');
const path = require('node:path');
const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8');
const output = path.resolve(process.argv[2] || 'Star-Isles.html');
const html = read('index.html')
  .replace('<link rel="stylesheet" href="style.css">', () => '<style>\n' + read('style.css') + '</style>')
  .replace(/<script src="(\w+\.js)"><\/script>/g, (_, name) => '<script>\n' + read(name) + '</script>')
  .replace(/src="(\w+\.svg)"/g, (_, name) =>
    'src="data:image/svg+xml;base64,' + Buffer.from(read(name)).toString('base64') + '"');
fs.writeFileSync(output, html);
console.log(output);
