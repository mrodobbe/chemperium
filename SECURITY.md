# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.x.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

We take security vulnerabilities seriously. If you discover a security issue in Chemperium, please report it responsibly.

### How to Report

1. **Do NOT** open a public GitHub issue for security vulnerabilities
2. Email the maintainers directly at [mrodobbe.dobbelaere@ugent.be](mailto:mrodobbe.dobbelaere@ugent.be)
3. Include the following information:
   - Description of the vulnerability
   - Steps to reproduce the issue
   - Potential impact
   - Any suggested fixes (optional)

### What to Expect

- **Acknowledgment**: We will acknowledge receipt of your report within 48 hours
- **Assessment**: We will investigate and assess the vulnerability within 7 days
- **Resolution**: We aim to release a fix within 30 days for confirmed vulnerabilities
- **Credit**: We will credit reporters in release notes (unless you prefer to remain anonymous)

## Security Best Practices

### For Users

1. **Keep Chemperium Updated**: Always use the latest version to benefit from security patches
2. **Validate Input Data**: Ensure your input CSV files come from trusted sources
3. **Review Model Sources**: Only load pretrained models from trusted sources
4. **Environment Isolation**: Consider using virtual environments or containers

### Security Features in Chemperium

- **No Pickle Files**: Chemperium uses SafeTensors and JSON for model serialization instead of pickle, preventing arbitrary code execution vulnerabilities
- **Input Validation**: SMILES strings are validated through RDKit before processing
- **Safe I/O**: The `safe_io` module provides secure serialization without pickle

### Known Limitations

- RDKit molecule parsing may have edge cases with malformed input
- Large input files could cause memory issues on systems with limited resources

## Scope

This security policy applies to:
- The Chemperium Python package (`chemperium`)
- Official pretrained models distributed with the package
- Documentation and example code

Third-party integrations and user-created models are outside the scope of this policy.
