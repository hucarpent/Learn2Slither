def validate_float(params, key, attr_name, errors, min_val=None,
                   max_val=None, error_type='float'):
    if key in params:
        try:
            value = float(params[key])
            if min_val is not None and value <= min_val:
                errors[key] = f'must be > {min_val}'
                return None
            elif max_val is not None and value > max_val:
                errors[key] = f'must be ≤ {max_val}'
                return None
            elif (min_val is not None and max_val is not None and
                  not (min_val < value <= max_val)):
                errors[key] = f'must be {min_val}-{max_val}'
                return None
            return value
        except ValueError:
            errors[key] = f'must be a {error_type}'
            return None
    return None


def validate_int(params, key, attr_name, errors,
                 min_val=None, max_val=None, valid_flag=None):
    if key in params:
        try:
            value = int(params[key])
            is_valid = True
            if min_val is not None and value < min_val:
                errors[key] = f'must be ≥ {min_val}'
                is_valid = False
            elif max_val is not None and value > max_val:
                errors[key] = f'must be ≤ {max_val}'
                is_valid = False
            if valid_flag is not None:
                valid_flag[0] = is_valid
            return value if is_valid else None
        except ValueError:
            errors[key] = 'must be an int'
            if valid_flag is not None:
                valid_flag[0] = False
            return None
    return None
