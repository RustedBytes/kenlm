use std::fs;
use std::io::{self, BufRead};

pub(crate) struct LuaTextFilter {
    pub(crate) lua: piccolo::Lua,
    pub(crate) executor: piccolo::StashedExecutor,
    pub(crate) function: piccolo::StashedFunction,
}

impl LuaTextFilter {
    pub(crate) fn from_path(path: &str) -> std::result::Result<Self, String> {
        let source = fs::read(path).map_err(|err| err.to_string())?;
        Self::from_source(Some(path), &source)
    }

    fn from_source(name: Option<&str>, source: &[u8]) -> std::result::Result<Self, String> {
        let mut lua = piccolo::Lua::core();
        lua.enter(|ctx| {
            let helpers = piccolo::Table::new(&ctx);
            helpers
                .set(
                    ctx,
                    "lower",
                    piccolo::Callback::from_fn(&ctx, |ctx, _, mut stack| {
                        let text = stack.consume::<String>(ctx)?;
                        stack.replace(ctx, text.to_ascii_lowercase());
                        Ok(piccolo::CallbackReturn::Return)
                    }),
                )
                .unwrap();
            helpers
                .set(
                    ctx,
                    "remove_punctuation",
                    piccolo::Callback::from_fn(&ctx, |ctx, _, mut stack| {
                        let text = stack.consume::<String>(ctx)?;
                        let filtered = text
                            .chars()
                            .map(|ch| if ch.is_ascii_punctuation() { ' ' } else { ch })
                            .collect::<String>();
                        stack.replace(ctx, filtered);
                        Ok(piccolo::CallbackReturn::Return)
                    }),
                )
                .unwrap();
            helpers
                .set(
                    ctx,
                    "collapse_whitespace",
                    piccolo::Callback::from_fn(&ctx, |ctx, _, mut stack| {
                        let text = stack.consume::<String>(ctx)?;
                        stack.replace(ctx, text.split_whitespace().collect::<Vec<_>>().join(" "));
                        Ok(piccolo::CallbackReturn::Return)
                    }),
                )
                .unwrap();
            ctx.set_global("kenlm", helpers).unwrap();
        });

        let executor = lua.enter(|ctx| ctx.stash(piccolo::Executor::new(ctx)));
        lua.try_enter(|ctx| {
            let closure = piccolo::Closure::load(ctx, name, source)?;
            ctx.fetch(&executor).restart(ctx, closure.into(), ());
            Ok(())
        })
        .map_err(|err| err.to_string())?;
        lua.finish(&executor);
        let function = lua
            .try_enter(|ctx| {
                let returned = ctx
                    .fetch(&executor)
                    .take_result::<Option<piccolo::Function>>(ctx)??;
                let function = match returned {
                    Some(function) => function,
                    None => <piccolo::Function as piccolo::FromValue>::from_value(
                        ctx,
                        ctx.get_global("filter"),
                    )?,
                };
                Ok(ctx.stash(function))
            })
            .map_err(|err| err.to_string())?;

        Ok(Self {
            lua,
            executor,
            function,
        })
    }

    fn apply(
        &mut self,
        line: &str,
        line_number: usize,
    ) -> std::result::Result<Option<String>, String> {
        self.lua.enter(|ctx| {
            let function = ctx.fetch(&self.function);
            ctx.fetch(&self.executor).restart(
                ctx,
                function,
                (
                    line.to_owned(),
                    i64::try_from(line_number).unwrap_or(i64::MAX),
                ),
            );
        });
        self.lua
            .execute::<Option<String>>(&self.executor)
            .map_err(|err| err.to_string())
    }
}

pub(crate) struct LuaFilterReader<'a, R> {
    pub(crate) inner: io::Lines<R>,
    pub(crate) filter: &'a mut LuaTextFilter,
    pub(crate) buffer: Vec<u8>,
    pub(crate) position: usize,
    pub(crate) line_number: usize,
}

impl<'a, R: BufRead> LuaFilterReader<'a, R> {
    pub(crate) fn new(reader: R, filter: &'a mut LuaTextFilter) -> Self {
        Self {
            inner: reader.lines(),
            filter,
            buffer: Vec::new(),
            position: 0,
            line_number: 0,
        }
    }

    fn refill(&mut self) -> io::Result<()> {
        self.buffer.clear();
        self.position = 0;
        while self.buffer.is_empty() {
            let Some(line) = self.inner.next() else {
                return Ok(());
            };
            self.line_number += 1;
            let line = line?;
            let Some(filtered) = self
                .filter
                .apply(&line, self.line_number)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?
            else {
                continue;
            };
            self.buffer.extend_from_slice(filtered.as_bytes());
            self.buffer.push(b'\n');
        }
        Ok(())
    }
}

impl<R: BufRead> io::Read for LuaFilterReader<'_, R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        let len = available.len().min(output.len());
        output[..len].copy_from_slice(&available[..len]);
        self.consume(len);
        Ok(len)
    }
}

impl<R: BufRead> BufRead for LuaFilterReader<'_, R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position >= self.buffer.len() {
            self.refill()?;
        }
        Ok(&self.buffer[self.position..])
    }

    fn consume(&mut self, amount: usize) {
        self.position = (self.position + amount).min(self.buffer.len());
    }
}
