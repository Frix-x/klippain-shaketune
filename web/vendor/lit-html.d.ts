/** The part of lit-html that the page uses */
export interface TemplateResult { readonly strings: TemplateStringsArray; readonly values: unknown[] }
export const nothing: unique symbol;
export function html(strings: TemplateStringsArray, ...values: unknown[]): TemplateResult;
export function svg(strings: TemplateStringsArray, ...values: unknown[]): TemplateResult;
export function render(value: unknown, container: Element | DocumentFragment): void;
