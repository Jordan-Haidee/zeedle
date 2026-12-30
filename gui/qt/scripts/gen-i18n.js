// Convert the original TS translation table into a QML library file.
const fs = require("fs");
const src = fs.readFileSync("D:/rs-projects/zeedle-nsh/ui/translations.ts", "utf8");
const start = src.indexOf("const translations:");
const end = src.indexOf("\nexport function parseLanguage");
const block = src.slice(start, end).replace(/^const translations:[^=]+=\s*/, "").trim().replace(/;$/, "");
const namesStart = src.indexOf("const languageNames");
const namesEnd = src.indexOf("const translations:");
const names = src.slice(namesStart, namesEnd).replace(/^const languageNames[^=]+=\s*/, "").trim().replace(/;$/, "");
const out = `.pragma library

var languageNames = ${names};

var translations = ${block};

function tr(language, english) {
    if (language === "en") return english;
    return (translations[english] || {})[language] || english;
}
`;
fs.writeFileSync("D:/rs-projects/zeedle-qtbridge/src/qml/i18n.js", out);
console.log("wrote i18n.js", out.length, "bytes");
