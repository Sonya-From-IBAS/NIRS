"""Audit every frozen encoder column on registered MySQL events without fitting or scoring."""
from collections import Counter
import json

import joblib
import numpy as np

from mysql_diagnostic_evaluation_data import admitted_releases, read_observations
from mysql_diagnostic_frozen import load_models
from mysql_diagnostic_model_input import diagnostic_contracts, diagnostic_matrices
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import study_matrices
from mysql_study_training_features import training_contracts
from mysql_study_validation_features import validation_contracts, validation_matrices
from register_mysql_study_training import PUBLIC_DOMAINS, load_training
from register_mysql_study_validation import load_validation
from storage import ROOT, Storage
from train_mysql_policy_repair import portable_record


PARAMETERS = {
    'slots': 'число позиций привязки', 'observed': 'число известных значений, включая SQL NULL',
    'nulls': 'число известных значений NULL', 'total_characters': 'суммарная длина известных значений в символах',
    'longest': 'длина самого длинного известного значения', 'numeric_texts': 'число известных значений в числовой записи',
    'quote_characters': 'число кавычек в известных значениях',
    'whitespace_characters': 'число пробельных символов в известных значениях',
    'keyword_tokens': 'число лексем, совпавших с SQL-ключевыми словами в известных значениях',
}
CONTEXT = {
    'evidence.comparisons': 'число выполненных элементарных сравнений политики с фактическими полями',
    'evidence.uncompared_clauses': 'число условий, которые интерпретатор политики не смог сравнить',
    'evidence.agreements': 'число выполненных условий', 'evidence.disagreements': 'число нарушенных условий',
    'evidence.agreement_fraction': 'доля выполненных условий среди сравнённых',
    'handler.changes_entitlement': 'обработчик назначает полномочия',
    'handler.delivers_report': 'обработчик выдаёт защищённый отчёт',
    'reference.direct_business_field': 'факт из разрешённой записи совпал с одноимённым полем заявки',
    'reference.resolved_record': 'использована запись, разрешённая приложением по ссылке',
}
EVIDENCE = {
    'effect_report': 'подтверждён обработчик выдачи отчёта',
    'effect_entitlement': 'подтверждён обработчик назначения полномочий',
    'mandate_known': 'адаптер смог проверить мандат операции',
    'outside_mandate': 'проверенное действие выходит за пределы мандата',
    'representation_known': 'адаптеру известно состояние поля, предъявленного обработчику',
    'field_omitted': 'сопоставление состояний показало отсутствие ожидаемого поля',
    'field_changed': 'сопоставление состояний показало изменение значения поля',
    'stage_known': 'журнал позволяет определить состояние поля на этапе проверки',
    'by_review': 'изменённое представление уже присутствовало к этапу проверки',
    'after_review': 'изменение представления произошло после этапа проверки',
}
STRUCTURE = {
    'characters': 'длина текста в символах', 'single_quotes_raw': 'число одинарных кавычек',
    'double_quotes_raw': 'число двойных кавычек', 'url_escape_markers_raw': 'число фрагментов процентного кодирования',
    'comparison_same_literal': 'число сравнений одинаковых литералов выбранными операторами',
    'comparison_different_literal': 'число сравнений отличающихся литералов одного типа выбранными операторами',
    'max_parenthesis_depth': 'максимальная глубина скобок', 'parenthesis_imbalance': 'модуль суммарного дисбаланса скобок',
    'unclosed_single_quote_hint': 'индикатор нечётного числа одинарных кавычек',
    'block_comment_count': 'число блочных комментариев', 'line_comment_count': 'число строчных комментариев',
    'executable_comment_count': 'число специальных комментариев, распознанных лексером',
    'comment_characters': 'число символов в комментариях', 'char_function_markers_raw': 'число маркеров функций кодов символов',
    'concat_markers_raw': 'число маркеров конкатенации', 'hex_markers_raw': 'число маркеров шестнадцатеричной записи',
    'catalog_markers_raw': 'число маркеров системных каталогов из списка лексера',
}
RELATIONS = {'equality': 'равенство', 'lower': 'нижняя граница', 'upper': 'верхняя граница', 'membership': 'принадлежность множеству'}
RECOMMENDATIONS = {
    'sql_structure': ('Описать форму SQL независимо от имён объектов.', 'Доступен из обычного журнала SQL. Возможна зависимость от стиля источника.',
                      'Исчезнет одна структурная характеристика SQL. Проверить вклад всего блока.', 'Сохранить для базовой модели'),
    'template_structure': ('Описать форму ожидаемой операции.', 'Даёт образец операции, но может кодировать стиль приложения.',
                           'Снизится зависимость от каталога шаблонов. Утратится информация об ожидаемой форме.', 'Сравнить с режимом только SQL'),
    'structure_delta': ('Сравнить фактическую и ожидаемую формы операции.', 'Учитывает расхождения. Качество зависит от привязки шаблона.',
                        'Исчезнет прямое сравнение структур запроса и шаблона.', 'Сравнить при наличии доверенного шаблона'),
    'parameters': ('Описать известные значения привязок без их раскрытия.', 'Различает свойства параметров. На частично восстановленных значениях счётчики неполны.',
                   'События с разными значениями будут чаще совпадать по остальным признакам.', 'Отдельно проверить наблюдаемые и восстановленные параметры'),
    'context': ('Сопоставить факты приложения с поддерживаемой политикой.', 'Помогает при поддержанном правиле. Наличие самого сравнения может указывать на источник.',
                'Может ослабнуть распознавание нарушений бизнес-правил. Может улучшиться перенос на другие приложения.', 'Оценивать отдельным контекстным блоком'),
    'evidence': ('Сделать состояние проверки различимым по данным приложения.', 'Даёт содержательный сигнал в поддержанном приложении. Нули зависят от покрытия адаптера.',
                 'Снижается зависимость от адаптера. События с одинаковым SQL и разными фактами могут стать неразличимыми.', 'Оценить доступность и сравнить удаление всего блока'),
    'tfidf_sql': ('Кодировать лексическую форму фактического SQL после маскирования.', 'Сохраняет локальную форму SQL. Частоты могут быть свойственны одному генератору.',
                  'Исчезнет данный токен или переход. Эффект проверяется на независимых формах запросов.', 'Оценивать всем блоком TF-IDF SQL'),
    'tfidf_template': ('Кодировать лексическую форму шаблона после маскирования.', 'Учитывает форму операции. Возможен перенос особенностей шаблона отдельного источника.',
                       'Уменьшится зависимость от формы шаблона. Часть различий ожидаемых операций исчезнет.', 'Сравнить с исключением всего TF-IDF шаблона'),
    'tfidf_cross': ('Учесть соседство в склеенной строке «SQL + шаблон».', 'Описывает искусственную границу двух текстов, чувствительную к оформлению.',
                    'Исчезнет связь последнего токена SQL и первого токена шаблона.', 'Кандидат на исключение как группа'),
}


def describe(name, family):
    head, _, key = name.partition('.')
    if family == 'tfidf':
        scopes = {token.split(':', 1)[0] for token in name.split()}
        block = {frozenset({'S'}): 'tfidf_sql', frozenset({'T'}): 'tfidf_template',
                 frozenset({'S', 'T'}): 'tfidf_cross'}[frozenset(scopes)]
        type_text = 'биграммы' if ' ' in name else 'униграммы'
        return block, f'Вес маскированной {type_text} {name} по TF-IDF. S — SQL, T — шаблон.'
    if family == 'evidence':
        return 'evidence', EVIDENCE[key]
    if head == 'context':
        if key.startswith('relation.'):
            _, relation, outcome = key.split('.')
            value = 'выполненных' if outcome == 'agrees' else 'нарушенных'
            return head, f'Число {value} сравнений типа «{RELATIONS[relation]}».'
        return head, CONTEXT[key]
    if head == 'parameters':
        return head, PARAMETERS[key]
    if key.startswith(('keyword_', 'operator_', 'token_')):
        kind, token = key.split('_', 1)
        what = {'keyword': 'ключевого слова', 'operator': 'оператора', 'token': 'токена типа'}[kind]
        measure = f'число вхождений {what} {token}'
    else:
        measure = STRUCTURE[key]
    where = {'sql_structure': 'SQL', 'template_structure': 'шаблон с нормализованными позициями',
             'structure_delta': 'разность SQL минус шаблон'}[head]
    return head, f'{where}, {measure}. К исходным измерениям применён log(1+x) до вычисления разности и масштабирования.'


def observation_availability(inputs, view):
    """Coverage of a meaningful measurement, independent of nonzero matrix cells."""
    counts = Counter()
    for raw in inputs:
        actual = bool(raw['sql'])
        template = bool(raw['template'])
        counts['sql'] += actual
        counts['template'] += template
        counts['both'] += actual and template
        record = portable_record({'input': raw}, view)
        features = record['features']
        params = features['parameters']
        counts['parameter_slots'] += template or params.get('observed', 0) > 0
        counts['parameter_observed'] += bool(params.get('observed', 0)) or (template and params.get('slots') == 0)
        counts['parameter_complete'] += bool(template) and params.get('observed', 0) == params.get('slots', 0)
        context = features['context']
        counts['comparison'] += bool(context.get('evidence.comparisons'))
        for relation in RELATIONS:
            prefix = f'relation.{relation}.'
            counts[prefix] += any(context.get(prefix + outcome, 0) for outcome in ('agrees', 'disagrees'))
        for name in CONTEXT:
            if name.startswith(('handler.', 'reference.')):
                counts[name] += name in context
    return counts


def coverage(name, block, counts, ref_counts, n):
    if block == 'evidence':
        key = name.partition('.')[2]
        if key in ('mandate_known', 'stage_known', 'representation_known'):
            return n
        if key.startswith('effect_'):
            return ref_counts['reference.effect_report'] + ref_counts['reference.effect_entitlement']
        required = {'outside_mandate': 'mandate_known', 'field_omitted': 'representation_known',
                    'field_changed': 'representation_known', 'by_review': 'stage_known', 'after_review': 'stage_known'}
        return ref_counts['reference.' + required[key]]
    if block == 'context':
        key = name.partition('.')[2]
        if key.startswith('relation.'):
            return counts[key.rsplit('.', 1)[0] + '.']
        return counts['comparison' if key.startswith('evidence.') else key]
    if block == 'parameters':
        return counts['parameter_slots' if name in ('parameters.slots', 'parameters.observed') else 'parameter_observed']
    kind = {'sql_structure': 'sql', 'template_structure': 'template', 'structure_delta': 'both',
            'tfidf_sql': 'sql', 'tfidf_template': 'template', 'tfidf_cross': 'both'}[block]
    return counts[kind]


def cohort_inputs(store):
    result = {}
    for phase, rows, builder, contracts in (
        ('train', load_training(store), study_matrices, training_contracts()),
        ('open', load_validation(store), validation_matrices, validation_contracts()),
    ):
        for source in ('superviz', 'context'):
            inputs = [r['input'] for r in rows if (r['input']['application'].lower() in PUBLIC_DOMAINS) == (source == 'superviz')]
            result[f'{phase}_{source}'] = (inputs, builder, contracts)
    diagnostic = read_observations(store, admitted_releases())
    result['diagnostic'] = ([r['input'] for r in diagnostic], diagnostic_matrices, diagnostic_contracts())
    return result


def frozen_columns(encoder):
    fitted = encoder.fitted
    numbers = fitted['vector'].get_feature_names_out()
    words = fitted['tfidf'].get_feature_names_out()
    columns = [(str(name), 'numeric', float(scale), None) for name, scale in zip(numbers, fitted['scale'].scale_, strict=True)]
    columns += [(str(name), 'tfidf', None, float(idf)) for name, idf in zip(words, fitted['tfidf'].idf_, strict=True)]
    columns += [(name, 'evidence', None, None) for name in REFERENCE_FEATURE_NAMES]
    if len({c[0] for c in columns}) != len(columns):
        raise ValueError('Column names must be unique within a stage')
    return columns


def run():
    store = Storage()
    models, meta = load_models(store)
    cohorts = cohort_inputs(store)
    result = {
        'cohorts': {k: len(v[0]) for k, v in cohorts.items()}, 'models': list(models),
        'freeze_sha256': meta['freeze_sha256'], 'stages': {}, 'rows': [],
        'available_definition': 'Число событий с измеримой величиной. Индикаторы известности определены для всех. Для измерений параметров достаточно хотя бы одного известного значения или известного пустого шаблона без позиций. Полнота по позициям приведена отдельно. Для контекстного счётчика конкретного отношения требуется сравнение этого типа.',
        'nonzero_definition': 'Число ненулевых ячеек после трансформации замороженным кодировщиком. Ноль встречается и при известном нулевом значении, и при недоступности.',
        'population': 'Обе матрицы построены на всех событиях каждой когорты. Это покрытие признаков. В эксперименте кодировщик типов подбирался только на атаках обучения.',
        'encoding': 'Численные столбцы масштабированы MaxAbsScaler. TF-IDF использует замаскированные токены S и T, униграммы и биграммы, sublinear_tf и L2-нормирование. Десять последних двоичных признаков добавлены без масштабирования.',
    }
    views = {bundle[stage + '_encoder'].sql_view for bundle in models.values() for stage in ('gate', 'type')}
    if len(views) != 1:
        raise ValueError('Coverage must be computed separately for each input view')
    view = views.pop()
    observed = {key: observation_availability(items, view) for key, (items, _, _) in cohorts.items()}
    result['complete_parameter_slots'] = {key: counts['parameter_complete'] for key, counts in observed.items()}
    for stage in ('gate', 'type'):
        encoders = {method: bundle[stage + '_encoder'] for method, bundle in models.items()}
        hashes = {method: joblib.hash(encoder, hash_name='sha1') for method, encoder in encoders.items()}
        if len(set(hashes.values())) != 1:
            raise ValueError('Encoder objects differ between classifiers. Separately audit each encoder.')
        encoder = next(iter(encoders.values()))
        columns = frozen_columns(encoder)
        accum = []
        for ix, (name, family, scale, idf) in enumerate(columns):
            block, meaning = describe(name, family)
            why, keep, remove, decision = RECOMMENDATIONS[block]
            accum.append(dict(stage=stage, index=ix, block=block, feature=name, meaning=meaning, why=why, keep=keep,
                              remove=remove, decision=decision, scale=scale, idf=idf, nonzero={}, available={}))
        for key, (items, builder, contracts) in cohorts.items():
            built = builder(items, contracts, encoder)
            matrix = built.with_journal.copy()
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            if matrix.shape != (len(items), len(columns)) or not np.isfinite(matrix.data).all():
                raise ValueError('Incorrect shape or non-finite matrix entries')
            nnz = np.bincount(matrix.indices, minlength=matrix.shape[1])
            ref_counts = dict(zip(REFERENCE_FEATURE_NAMES, map(int, nnz[-len(REFERENCE_FEATURE_NAMES):]), strict=True))
            for row, nz in zip(accum, nnz, strict=True):
                available = coverage(row['feature'], row['block'], observed[key], ref_counts, len(items))
                if not 0 <= nz <= available <= len(items):
                    raise ValueError(f'Coverage inconsistency: {key}, {row["feature"]}, {nz}, {available}')
                row['nonzero'][key] = int(nz)
                row['available'][key] = int(available)
        result['stages'][stage] = dict(width=len(columns), families=dict(Counter(c[1] for c in columns)),
                                       methods=list(encoders), encoder_sha1_by_model=hashes)
        result['rows'].extend(accum)
    return result


if __name__ == '__main__':
    result = run()
    out = ROOT / '.local/full_data_review/features.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('cohorts', 'stages')}, ensure_ascii=True))
