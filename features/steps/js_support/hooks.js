import { After, BeforeAll, setDefaultTimeout, setWorldConstructor } from '@cucumber/cucumber';

import { GuiWorld } from './world.js';

setDefaultTimeout(20000);
setWorldConstructor(GuiWorld);

BeforeAll(function () {});

After(async function () {
  if (typeof this.reset === 'function') {
    await this.reset();
  }
});
