# Security policy

Talaria acts on your computer with your permissions, so security reports get priority.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting instead:
**Security → Report a vulnerability** on this repository.

Include what an attacker could do, the steps to reproduce it, and the version (`hermes plugins list`). You will get
an answer within a few days, and credit in the fix if you wish.

## The Mac app

Your Mac builds Talaria Live from the sources in the plugin, at the commit you installed. This build of the plugin downloads no app already
built: the one that can, on GitHub's `main` branch, says how to check it.

## In scope

- A way to make Talaria act without the yes it promises (whatever Hermes's approvals are set to), or without the approval
  your setting requires.
- A way around its fixed refusals: the password managers and the banking, payment and tax sites of its lists, card numbers and
  IBANs. The [README](README.md#safety-and-privacy) says which limits are already known.
- Text on screen (a web page, an email, a document) that makes Talaria do something you did not ask for.
- A way to make the install put another app in place than the one built from these sources.
