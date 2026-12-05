// Build the research workbook from aggregate audits and the sealed evaluation.
// Run the four audit_mysql_{cohort_quality,source_fields,model_columns,data_rules}.py
// scripts first. The workspace spreadsheet runtime is linked under the scratch folder.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const scratch = path.join(root, '.local/full_data_review');
const runtime = createRequire(path.join(scratch, 'runtime.cjs'));
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(runtime.resolve('@oai/artifact-tool')).href);
const read = async file => JSON.parse(await fs.readFile(file, 'utf8'));
const [fields, features, rules, quality, evaluations] = await Promise.all([
  ...['fields', 'features', 'rules', 'quality'].map(n => read(path.join(scratch, n + '.json'))),
  read(path.join(root, 'results/mysql_diagnostic_ml_v1/evaluation.json')),
]);
const groups = ['train_superviz','train_context','open_superviz','open_context','diagnostic'];
const groupNames = {train:'Обучение, вместе',open:'Валидация, вместе',diagnostic:'Диагностика',
  train_superviz:'Обучение / Superviz26',train_context:'Обучение / синтетика',
  open_superviz:'Валидация / Superviz26',open_context:'Валидация / синтетика'};
const family = {sql_structure:'Структура SQL',template_structure:'Структура шаблона',
  structure_delta:'Отличия от шаблона',parameters:'Параметры',context:'Прикладные правила',
  evidence:'Эффект, полномочия и журнал',tfidf_sql:'TF-IDF текста SQL',
  tfidf_template:'TF-IDF шаблона',tfidf_cross:'TF-IDF на стыке SQL и шаблона'};
const stages = {gate:'Атака или норма',type:'Тип атаки'};
const labelName = {legit:'Штатный',sqli:'SQL-инъекция',privilege:'Повышение привилегий',
  exfiltration:'Эксфильтрация',obfuscated:'Обфускация'};
const views = {sql_exact:'Точный SQL',sql_masked:'Текст после маскирования',sql_template_values_exact:'Точный SQL + шаблон + значения'};
const orderedFields = [...fields.fields].sort((a,b) => {
  const priority = ['sql','template','values','parameter_status','parameter_origin','parameter_contract','policy','reference_evidence'];
  const idx = p => {const i = priority.indexOf(p);return i < 0 ? 99 : i;};
  return idx(a.path)-idx(b.path) || a.path.localeCompare(b.path);
});
const workbook = Workbook.create();
const meta = [];
const blue = '#233B50', tint = '#B9C9D3';
const col = n => String.fromCharCode(65+n);
const lit = v => typeof v === 'string' && v.startsWith('=') ? "'" + v : v ?? null;
function sheet(name,title,note,headers,widths,rows,{numeric=[],fraction=[],decimal=[],filter=true,tall=32,first=2}={}) {
  if(rows.some(r=>r.length!==headers.length)) throw Error('Row width '+name);
  const s = workbook.worksheets.add(name);
  const n = headers.length, last = col(n), bottom = 6+rows.length;
  s.showGridLines=false;
  if(name === 'Выводы') s.tabColor=blue;
  s.getRange('A1:A2').format.columnWidth=2.83203125;
  widths.forEach((v,i)=>{s.getCell(0,i+1).format.columnWidthPx=v;});
  const band=s.getRange('B2:'+last+'2');
  band.format.borders={bottom:{style:'thin',color:tint}};
  s.getRange('B2').values=[[title]];
  s.getRange('B2').format.font={name:'Helvetica Neue',size:14,bold:true,color:blue};
  s.getRange('B2').format.rowHeight=22;
  s.getRange('B3').values=[[name]];
  s.getRange('B3').format.font={name:'Helvetica Neue',size:10,color:'#336B87'};
  s.getRange('B5').values=[[note]];
  s.getRange('B5').format.font={name:'Helvetica Neue',size:10,italic:true,color:blue};
  const head=s.getRangeByIndexes(5,1,1,n);
  head.values=[headers];
  if(rows.length){
    const body=s.getRangeByIndexes(6,1,rows.length,n);
    for(let i=0;i<rows.length;i+=750){
      const batch=rows.slice(i,i+750);
      s.getRangeByIndexes(6+i,1,batch.length,n).values=batch.map(r=>r.map(lit));
    }
    if(filter){
      const table=s.tables.add('B6:'+last+bottom,true,'Audit'+(meta.length+1));
      table.style='TableStyleLight1';
      table.showBandedRows=false;
      table.showFilterButton=true;
    }
    body.format.font={name:'Helvetica Neue',size:10,color:'#142838'};
    body.format.wrapText=true; body.format.verticalAlignment='center';
    body.format.rowHeight=tall;
    const heights = rows.map(r => {
      let lines=1;
      r.forEach((v,j) => {if(typeof v==='string'){
        const capacity=Math.max(8,Math.floor((widths[j]-10)/7.6));
        const words=v.split(/\s+/);
        let length=0, count=1;
        for(const word of words){
          if(length && length+1+word.length>capacity){count++;length=0;}
          const extra=Math.max(0,Math.ceil(word.length/capacity)-1);
          count+=extra; length=(extra?word.length-extra*capacity:word.length)+ (length?length+1:0);
        }
        lines=Math.max(lines,count);
      }});
      return Math.max(tall,lines*14+3);
    });
    for(let i=0;i<heights.length;){
      let j=i+1;while(j<heights.length&&heights[j]===heights[i])j++;
      if(heights[i]!==tall)s.getRangeByIndexes(6+i,1,j-i,1).format.rowHeight=heights[i];
      i=j;
    }
    for(const [cols,fmt] of [[numeric,'#,##0'],[fraction,'0.0%'],[decimal,'0.000']])
      for(const ix of cols){ const rr=body.getColumn(ix);rr.setNumberFormat(fmt);rr.format.horizontalAlignment='right'; }
  }
  head.format={fill:'#F2F2F2',font:{name:'Helvetica Neue',bold:true,size:10,color:blue},wrapText:true,
    horizontalAlignment:'center',verticalAlignment:'center',rowHeight:32};
  if(filter)s.freezePanes.freezeRows(6);
  meta.push({name,rows:rows.length,cols:n,first,filter});
  return s;
}

const operations = rules.operations;
const opsCount = new Set(operations.map(r=>[r.split,r.application,r.operation].join('/'))).size;
const cOpen=fields.collisions.find(r=>r.split==='open_context' && r.view==='sql_exact');
const total=Object.values(fields.groups).reduce((a,b)=>a+b,0);
const caseInfo = (split,label) => quality.counts.find(r=>r.cohort===split&&r.label===label);
const obCount=quality.obfuscation.reduce((s,r)=>s+r.other_class,0);
const diagnosticKnown=quality.counts.filter(r=>r.cohort==='diagnostic').reduce((s,r)=>s+r.known,0);
const knownMatches=quality.counts.filter(r=>['open_context','train_context'].includes(r.cohort)).reduce((s,r)=>s+r.matches_attack,0);
const publicMajority=quality.parameter_status.filter(r=>r.cohort==='open_superviz').reduce((s,r)=>s+r.matches,0);
const rawDiag=evaluations.models.LinearSVC.identifiability;
const matDiag=evaluations.matrix_analysis.LinearSVC;
sheet('Выводы','Какие данные оставить SQL-детектору','Срез проекта на 05.12.2026. Числа описывают действующие выборки трёх моделей. Решения в правой колонке предлагаются для следующего опыта.',
  ['Вопрос','Что показала проверка','Решение для диплома'],
  [190,478,430],[
    ['Главная проблема',`Во всех ${cOpen.rows} синтетических записях открытой валидации одинаковый SQL встречается с разными классами. Даже зная разметку и выбирая лучший класс для каждого текста, можно угадать максимум ${cOpen.max_correct} из ${cOpen.rows}. Шаблон и значения дают тот же предел.`,'Основную оценку строить на типичных запросах, для которых метку можно обосновать по доступному входу. Зависимые от полномочий события выделить в отдельную оценку.'],
    ['Почему качество упало',`В ${knownMatches} контекстных событиях обучения и открытой валидации результат проверки полномочий совпал с ответом «атака или норма». В диагностике он доступен у ${diagnosticKnown} из ${fields.groups.diagnostic}. Отключение двух признаков на прежних событиях изменило решения всех трёх моделей.`,'Хранить вердикт для проверки. Из основного входа убрать оба признака и старые производные, которые вычисляют тот же ответ. Само правило оценить отдельно.'],
    ['Инъекции и параметры',`На открытых данных Superviz26 один статус восстановления параметров даёт ${publicMajority} верных ответов из 300. Внешняя диагностика содержит 0 SQLi.`,'Хранить происхождение параметров для аудита. Отдельно проверять качество на запросах с реально переданными значениями, с восстановленными и без них.'],
    ['Что называется обфускацией',`Для всех ${obCount} событий обфускации SQL точно совпал со штатным шаблоном после подстановки переданных значений. Тот же SQL встречается с другой меткой. В сценарии скрывается или меняется поле заявки.`,'Сохранить класс. Для основного корпуса выбрать случаи с наблюдаемой маскировкой текста и штатные примеры похожего оформления. Сокрытие в интерфейсе учитывать отдельно.'],
    ['Что известно о переобучении',`На ${fields.groups.diagnostic} событиях две линейные модели пропустили все 900 атак, лес обнаружил 53. Результат относится к новым синтетическим операциям трёх атакующих классов. Вклад каждой колонки и скрытой причины по отдельности ещё не измерен.`,'Сравнить три вновь обученные модели при одинаковом разбиении по операциям. Для окончательной оценки использовать новые отложенные данные по всем пяти классам.'],
    ['Что вошло в аудит',`${total} событий, ${opsCount} операций, ${orderedFields.length} путей входного объекта, ${features.rows.length} колонок двух ступеней и ${rules.rules.length} документированных правил. Хранилище PostgreSQL, диалект исследуемых запросов MySQL.`,'«Поля» и «Пропуски» описывают исходные записи. «Признаки ML» и «Измеримость ML» показывают, что дошло до модели. «Правила» и «Операции» раскрывают основания разметки и обработки.'],
  ],{filter:false,tall:34});

const blocks = [
  ['Текст SQL','Основной вход','Доступен во всех пяти когортах. В открытой контекстной части предел строгой точности только по тексту составляет 50%.','Сохранить текст и структуру. Для каждой метки при разметке указать наблюдаемое основание в SQL.','Прогнать все три модели на отложенных операциях и разобрать ошибки отдельно для пяти классов.'],
  ['Шаблон и значения','Дополнительный вход','Добавление точных шаблона и значений не повысило потолок в текущей открытой контекстной части. На Superviz26 привязки реконструированы.','Сохранить отдельным вариантом входа. Приложение может передать SQL без шаблона.','На тех же событиях сравнить вариант с шаблоном и значениями и вариант с одним SQL. Отдельно показать примеры с настоящими привязками.'],
  ['Статус восстановления и пропуски','Контроль происхождения','Статус восстановления привязок один правильно предсказывает 289 из 300 открытых меток Superviz26.','Хранить для контроля качества. Отключать как источник сигнала для главной модели, включая косвенный счётчик неизвестных значений в сравнительном опыте.','Проверить классы внутри одного статуса. Не заполнять пропуски вымышленными параметрами.'],
  ['Готовое решение по полномочиям','Исключить из основного ML','Два флага полностью разделили атаку и норму в контекстных обучающих и открытых данных. В диагностике результат проверки не определён.','Оставить как отдельный проверяемый детектор правил. Сохранить сырой контекст для экспериментов, где он действительно доступен.','Сравнить правило отдельно и модели, заново обученные без вердикта и его производных.'],
  ['Правила и факты предметной области','Только контекстная оценка','У старого вычислителя хотя бы одно сравнение прошло на 4 192 из 4 200 учебных синтетических событий, 0 из 900 открытых и 36 из 1 128 диагностических.','Работа по одному SQL не должна требовать должности, истории согласования платежа или сведений об авторе. Для контекстного детектора явно требовать лишь доступные до решения факты.','Считать отдельно долю событий, где проверка применима, и качество на этой доле.'],
  ['Причина обфускации','Пересмотреть состав класса','Все 1 150 меток относятся к синтетике. При совпадении текста другая основная метка встречается у каждой записи.','Для основного теста определить маскировку в самом SQL. Существующие случаи оставить как тест прикладной маскировки.','Проверить обе стороны каждой пары и отдельно штатные запросы с необычным оформлением.'],
  ['Маскирование имён и TF-IDF','Проверить отдельным блоком','В двух ступенях разные словари. После маскирования в обучающем Superviz26 появляются группы текстов с разными метками.','Сравнить структурные признаки с добавлением только TF-IDF SQL. Имя приложения, источника и операции оставить для разбиения.','Измерить устойчивость к переименованию и перенос на новые операции.'],
  ['Нулевые колонки','Кандидаты на упрощение','На всех пяти когортах 13 численных признаков каждой ступени всегда равны нулю. Среди примеров — parameters.nulls и template_structure.line_comment_count.','Пометить как неинформативные на этом корпусе. Уточнить, какие нули вызваны отсутствием источника.','Проверить на учебных группах с иными запросами. Решение об исключении принимать до нового финального теста.'],
  ['Разметка и источники','Сохранить для оценки','Все SQLi в действующих выборках относятся к Superviz26 по авторской разметке кампании. Остальные атакующие классы происходят из синтетики.','Сохранить первичные и допустимые метки с основанием. Источник, ID, причина сценария и эталон доступны оценщику.','Собрать новый контроль по каждому классу. Проверить перенос внутри источников и между ними.'],
];
sheet('Решения по блокам','Что оставить в основном детекторе','Рекомендации относятся к задаче распознавания распространённых вредоносных SQL. Изменения корпуса и переобучение в этот аудит не входят.',
 ['Блок','Роль','Измеренное основание','Рекомендация','Как проверить эффект'],
 [220,190,420,435,390],blocks,{tall:32});
const orderedCounts=groups.flatMap(g=>Object.keys(labelName).map(l=>caseInfo(g,l)||{cohort:g,label:l}));
sheet('Состав','Какие события доступны для проверки','Единица — событие. Одно приложение или операция может иметь несколько классов. Числа приложений по строкам не суммируются.',
 ['Выборка','Основной класс','Событий','Приложений','Операций','Диалект MySQL','Есть SQL','Есть шаблон','Есть список со значениями¹','Мандат известен','Разрешено','Запрещено','Мандат неизвестен','Состояние поля известно','Стадия изменения известна'],
 [185,170,84,96,88,103,84,99,142,112,92,92,120,125,133],
 orderedCounts.map(r=>[groupNames[r.cohort],labelName[r.label],...['rows','applications','operations','mysql','has_sql','has_template','has_values','known','allowed','denied','unknown','review_known','stage_known'].map(k=>r[k]??0)]),
 {numeric:Array.from({length:13},(_,i)=>i+2),tall:21});

sheet('Поля','Что содержат поля входной записи','Одна строка на путь. Для каждого поля точные подсчёты по пяти источникам и выборкам приведены на листе «Пропуски».',
 ['Поле исходного входа','Группа','Типы','Что хранится','Зачем существует','Если оставить','Если убрать','Решение','Нет пути, всего','Есть содержимое, всего','Источник определения'],
 [310,165,94,310,310,345,345,355,100,123,290],orderedFields.map(f=>[f.path,f.group,f.types.join(', '),f.description,f.purpose,f.keep,f.remove,f.recommendation,
   groups.reduce((s,g)=>s+f.counts[g].missing,0),groups.reduce((s,g)=>s+f.counts[g].nonempty,0),f.source]),{numeric:[8,9],tall:32});
sheet('Пропуски','Где поле отсутствует или пустует','Отсутствие пути, явный null, пустой контейнер и заполненное значение подсчитаны раздельно. В массивах последние три категории могут пересекаться.',
 ['Поле исходного входа','Выборка','Всего событий','Есть путь','Нет пути','С явным null','С пустым значением','С непустым значением','С разными типами','Только null','Только пустое'],
 [340,188,100,82,82,102,120,138,120,98,105],
 orderedFields.flatMap(f=>groups.map(g=>{const c=f.counts[g];return [f.path,groupNames[g],fields.groups[g],c.present,c.missing,c.null,c.empty,c.nonempty,c.mixed,c.only_null,c.only_empty];})),
 {numeric:[2,3,4,5,6,7,8,9,10],tall:18});
sheet('Признаки ML','Что получает каждый классификатор','Индекс начинается с нуля внутри ступени. Три модели одной ступени имеют идентичный кодировщик. Обучающие словари двух ступеней различаются.',
 ['Ступень','Индекс','Колонка модели','Блок','Что измеряет','Зачем добавлена','Если оставить','Если убрать','Решение','Масштаб MaxAbs','Вес IDF'],
 [148,69,250,195,320,290,330,330,295,115,98],
 features.rows.map(r=>[stages[r.stage],r.index,r.feature,family[r.block],r.meaning,r.why,r.keep,r.remove,r.decision,r.scale,r.idf]),
 {numeric:[1],decimal:[9,10],tall:32});
const cohortShort=['Обуч. SV','Обуч. синт.','Вал. SV','Вал. синт.','Диагн.'];
sheet('Измеримость ML','Доступность и активность каждой колонки','Доступно означает, что величину можно измерить. Ненулевое значение подсчитано в реальной матрице. Размеры пяти когорт в том же порядке указаны на листе «Методика».',
 ['Ступень','Индекс','Колонка модели',...cohortShort.map(n=>n+' доступно'),...cohortShort.map(n=>n+' ненулевое')],
 [154,68,295,...Array(10).fill(106)],features.rows.map(r=>[stages[r.stage],r.index,r.feature,...groups.map(g=>r.available[g]),...groups.map(g=>r.nonzero[g])]),
 {numeric:[1,3,4,5,6,7,8,9,10,11,12],tall:18});
sheet('Правила','Какие правила действуют и зачем','Правила подготовки, разметки, допуска, кодирования и проверки. Влияние предложенного изменения на качество требует контрольного опыта, если в описании нет измерения.',
 ['Код','Группа','Правило','Что происходит','Где применяется','Зачем добавлено','Если оставить','Если убрать','Решение','Основание'],
 [195,162,235,345,325,300,330,330,305,320],
 rules.rules.map(r=>[r.id,r.group,r.title,r.description,r.availability,r.purpose,r.keep,r.remove,r.recommendation,r.source]),{tall:32});
sheet('Операции','Какие операции представлены в данных','Одна строка объединяет события одной операции и семейства. Классы соответствуют строгой первичной метке.',
 ['Часть','Источник','Приложение','Операция','Семейство','Правило','Событий','Штатные','SQLi','Привилегии','Эксфильтрация','Обфускация','Доступность','Основание'],
 [150,192,185,240,190,195,86,86,75,97,128,105,260,260],operations.map(r=>[groupNames[r.split]||r.split,groupNames[r.source_group]||r.source_group,r.application,r.operation,r.family,r.rule_id,r.rows,r.legit,r.sqli,r.privilege,r.exfiltration,r.obfuscated,r.available,r.source]),
 {numeric:[6,7,8,9,10,11],tall:24});

const collisionRows=fields.collisions.map(r=>[groupNames[r.split],views[r.view],r.rows,r.unique,r.conflicting_keys,r.conflicting_rows,r.compatible_conflicting_keys,r.incompatible_conflicting_keys,r.max_correct,null,r.max_supported_correct,null]);
const colSheet=sheet('Различимость','Какие классы вообще можно различить по данному входу','Потолок на этих записях — число верных при лучшем постоянном ответе для каждого одинакового входа. Модель может показать меньше. Это оценка строгой accuracy или попадания в допустимые метки.',
 ['Выборка','Сравниваемые данные','Событий','Различных входов','Входы с разными метками','Событий в таких входах','Есть общий допустимый класс¹','Нет общего допустимого класса¹','Макс. верных строго','Потолок строгой accuracy','Макс. в допустимом классе','Потолок с доп. метками'],
 [181,222,90,110,138,141,148,155,126,143,154,146],collisionRows,{numeric:[2,3,4,5,6,7,8,10],fraction:[9,11],tall:21});
for(let i=0;i<collisionRows.length;i++){
  const n=7+i;
  colSheet.getRange('K'+n).formulas=[['=IFERROR(J'+n+'/D'+n+',"n.a.")']];
  colSheet.getRange('M'+n).formulas=[['=IFERROR(L'+n+'/D'+n+',"n.a.")']];
}
const keyName={id:'ID события',sql:'Дословный SQL',template:'Дословный шаблон',application:'Приложение',operation:'Приложение + операция'};
sheet('Пересечения','Пересечения между выборками','Сравниваются множества уникальных значений. Две учебные и валидационные базы Superviz26 общие на уровне приложения. Внутри выборок повторяемость отдельно измерена на листе «Различимость».',
 ['Первая выборка','Вторая выборка','Что сверяли','Уникальных в первой','Уникальных во второй','Общих значений'],
 [182,182,242,150,155,136],quality.overlap.map(r=>[groupNames[r.first],groupNames[r.second],keyName[r.key],r.left,r.right,r.intersection]),{numeric:[3,4,5],tall:19});
sheet('Статус привязок','Что предсказывает один статус восстановления на Superviz26','Для каждого состояния выбран самый частый класс в обучении. Применён тот же выбор к открытой валидации. Полнота восстановленного списка и происхождение от драйвера — разные характеристики.',
 ['Выборка','Статус восстановления','Штатные','SQLi','Решение по обучению','Верных'],
 [188,190,101,85,200,100],quality.parameter_status.map(r=>[groupNames[r.cohort],r.status,r.legit,r.sqli,labelName[r.train_majority],r.matches]),{numeric:[2,3,5],tall:19});
sheet('Обфускация','Что означает метка обфускации в действующих данных','Сравнение выполнено по точному тексту внутри каждой когорты. Все проверенные шаблоны с меткой obfuscated используют числовые привязки.',
 ['Выборка','Событий obfuscated','Точно воспроизводит шаблон с параметрами','Такой же SQL с другим классом','Такой же SQL со штатной меткой'],
 [201,138,237,210,220],quality.obfuscation.map(r=>[groupNames[r.cohort],r.rows,r.reproduced,r.other_class,r.also_legit]),{numeric:[1,2,3,4],tall:22});
const published=Object.entries(evaluations.models).map(([m,v])=>[m,evaluations.open_context_comparison[m].macro_f1,v.overall.macro_f1_present,v.overall.binary_confusion.tp,v.overall.binary_confusion.fn,v.overall.false_alarms,v.overall.by_class.obfuscated.recall]);
sheet('Модели','Открытая проверка и перенос на новые операции','Macro-F1 по четырём представленным классам. На открытой контекстной проверке 900 событий, на диагностике 1 128, в том числе 900 атак и 228 штатных. Метрики взяты из сохранённого прогона.',
 ['Модель','Macro-F1, открытая','Macro-F1, диагностика','Обнаружено атак, диагностика','Пропущено атак, диагностика','Ложных тревог, диагностика','Recall обфускации, диагностика'],
 [205,137,149,162,167,155,169],published,{numeric:[3,4,5],fraction:[6],decimal:[1,2],tall:22});
const zeroed=[[450,0,0,0],[450,0,0,0],[439,29,21,16]];
sheet('Отключение признаков','Что меняется при отключении двух признаков полномочий','Те же 450 атак и 450 штатных открытой синтетической валидации, те же обученные веса и пороги. Два флага переведены в состояние «неизвестно».',
 ['Модель','Обнаружено атак, полный вход','Ложных тревог, полный вход','Обнаружено атак, без флагов','Ложных тревог, без флагов','Источник'],
 [190,171,166,172,162,285],['LogisticRegression','LinearSVC','RandomForest'].map((m,i)=>[m,...zeroed[i],'docs/mysql_diagnostic_ml.md']),{numeric:[1,2,3,4],tall:21});

const methods=[
 ['Границы исследования','Действующие версии для анализа трёх зафиксированных ML-моделей. NIRS и SQLStateGuard отложены. Старые снимки, неподключённые источники, отдельный финальный тест и история прогонов не входят в знаменатели.','src/register_mysql_study_training.py; src/register_mysql_study_validation.py; src/mysql_diagnostic_evaluation_data.py'],
 ['Размеры групп для таблиц признаков',groups.map(g=>groupNames[g]+' — '+fields.groups[g]).join('. ')+'.','Строки активных релизов PostgreSQL'],
 ['¹ Список со значениями','Непустой контейнер значений ещё может содержать незаполненные позиции. На Superviz26 отсутствуют независимые привязки драйвера. Статус восстановления и доступность каждого входа показаны отдельно.','src/audit_mysql_cohort_quality.py; src/audit_mysql_model_columns.py'],
 ['¹ Согласуемость меток','Число групп среди входов с разными основными метками. Общая допустимая метка означает, что один ответ подходит всем событиям в конкретной группе.','src/audit_mysql_source_fields.py'],
 ['Доступность колонки ML',features.available_definition,'src/audit_mysql_model_columns.py'],
 ['Ненулевое значение',features.nonzero_definition,'src/audit_mysql_model_columns.py'],
 ['Кому доступна вторая ступень',features.population,'src/audit_mysql_model_columns.py'],
 ['Все позиции шаблона известны',groups.map(g=>groupNames[g]+' — '+features.complete_parameter_slots[g]+' из '+fields.groups[g]).join('. ')+'. Считаются и шаблоны с нулём позиций. Это вычисление по входу кодировщика. Авторский статус восстановления источника дан отдельно.','src/audit_mysql_model_columns.py'],
 ['Вход модели',features.encoding,'src/audit_mysql_model_columns.py'],
 ['Исходы решений','Подсчёты и результаты отключения флагов измерены. Описания последствий удаления остальных полей и правил — обоснованные ожидания. Проверка причинности требует переобучения при тех же разделах.','docs/mysql_diagnostic_ml.md'],
 ['Исходный вход и признаки',`В диагностике ${rawDiag.distinct_observable_inputs} разных полных наблюдаемых входов после исключения технических ID. У ${rawDiag.conflicting_inputs} пар разные строгие метки при совпадающем входе. После кодирования остаётся ${matDiag.distinct_joint_vectors} различных комбинаций векторов двух ступеней. Строгий предел на них — ${matDiag.strict_correct_ceiling} из 1 128.`,'results/mysql_diagnostic_ml_v1/evaluation.json'],
 ['Как проверить исправление','Сначала вручную подтвердить, какие метки можно обосновать видимым SQL. Собрать обучающие и отложенные группы по этому правилу. Последовательно сравнить SQL, SQL с шаблоном и значениями, затем доступные факты до решения. Во всех трёх моделях сравнить macro-F1, recall каждого класса и FPR на норме при одинаковых группах.','Предложение по итогам аудита'],
 ['Статус диагностики','Эти 1 128 событий уже разобраны. Они подходят для воспроизведения и проверки регрессий. После изменения подготовки по результатам этого аудита итоговую проверку провести на новой отложенной группе, включая SQLi.','docs/mysql_diagnostic_ml.md'],
 ...Object.entries(fields.definitions).map(([k,v])=>[k,v,'src/audit_mysql_source_fields.py']),
];
sheet('Методика','Как читать подсчёты и воспроизвести результат','Причины и правила определены по исходному коду, реестру операций и действующим артефактам. Один путь внутри массива может дать несколько значений в одном событии.',
 ['Термин','Определение или ограничение','Основание'],[224,620,358],methods,{tall:28});

const out=path.join(root,'results/mysql_data_audit_v1');
await fs.mkdir(out,{recursive:true});
workbook.recalculate();
const peek=await workbook.inspect({kind:'table',range:'Различимость!I7:M7',include:'values,formulas',tableMaxRows:1,tableMaxCols:5,maxChars:700});
console.log(peek.ndjson);
const errors=await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:5},maxChars:420});
console.log(errors.ndjson);
const file=await SpreadsheetFile.exportXlsx(workbook);
const exportPath=path.join(scratch,'mysql_data_audit.xlsx');
await file.save(exportPath);
await fs.copyFile(exportPath,path.join(out,'mysql_data_audit.xlsx'));
await fs.writeFile(path.join(scratch,'sheets.json'),JSON.stringify(meta),'utf8');
await fs.mkdir(path.join(scratch,'previews'),{recursive:true});
for(const [i,t] of meta.entries()){
  const preview=await workbook.render({sheetName:t.name,range:i===0?'A1:D9':'A1:'+col(Math.min(4,t.cols))+'9',scale:0.9,format:'png'});
  await fs.writeFile(path.join(scratch,'previews',String(i+1).padStart(2,'0')+'.png'),new Uint8Array(await preview.arrayBuffer()));
}
console.log(meta.map(t=>t.name+' '+t.rows).join(', '));
